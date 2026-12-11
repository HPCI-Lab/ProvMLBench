"""Tracker adapters. Each tool = one small class (its LOC = integration friction).
Interface: start(cfg), step(name, inputs, outputs), metric(k, v, step), end(), edges()."""

from pathlib import Path
import os, warnings
import json, yaml
import time
from urllib.parse import urlparse
import warnings

def _cfg_dir(c, attr: str, default: str) -> str:
    d = getattr(c, "dir", None)
    if d:
        return str(d)
    val = getattr(c, attr, None)
    return str(val) if val else default

def flat_attrs(d, pre=""):
    """{"params": {"lr": .1}, "status": "ok"} -> {"params.lr": .1, "status": "ok"} (lists stay values)."""
    out = {}
    for k, v in d.items():
        out.update(flat_attrs(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out

class Base:
    offline = False   # set by make()
    exported = False   # True if an export step (e.g. mlflow2prov) ran
    def export(self): pass   # optional post-run export, timed separately as export_s
    # "lib" = graph read back from the tool's persisted data. Anything else = NOT evaluated for recall:
    # "unreadable_offline" (tool cannot be queried offline) | "readback_failed" (our reader raised) | "memory_fallback"
    edges_source = "lib"
    # ---- optional capture-fidelity hooks (src/fidelity.py). Harness calls step_attrs(name, attrs) right BEFORE step(name,..).
    def step_attrs(self, name, attrs): self.__dict__.setdefault("_attrs", {})[name] = attrs   # stash; step() consumes it
    def _take_attrs(self, name): return self.__dict__.get("_attrs", {}).pop(name, None)
    def prepare_shared(self): pass   # one-time store init before concurrent workers start (what `aim init` / `mlflow` setup do in real jobs)
    def read_store(self):
        """Read (edges, attrs) back from the PERSISTED store using a fresh, never-started instance (so nothing can come
        from in-memory state). attrs = {step: {flat_key: value}} or None if the tool has no attribute support here.
        Return None if this adapter cannot read its store (-> level reported as not_supported, not as 0)."""
        return None
    def __init__(self, c): self.c = c
    def start(self, cfg): pass
    def step(self, name, inputs, outputs): pass
    def metric(self, k, v, step=None): pass
    def end(self): pass
    def edges(self): return set()   # edges recoverable from the tool
    def tracker_paths(self) -> list[Path]:
        d = getattr(self.c, "dir", None)
        return [Path(d)] if d else []

class NoneT(Base):
    pass
 
class MLflow(Base):
    def start(self, cfg):
        import os
        import mlflow
 
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        self.m = mlflow
        mlflow.set_tracking_uri(self.c.uri)
        self.run = mlflow.start_run()
        mlflow.log_dict(dict(cfg), "cfg.json")
    def step(self, name, inputs, outputs):
        a = self._take_attrs(name)
        with self.m.start_run(run_name=name, nested=True):
            tags = {"inputs": ",".join(inputs), "outputs": ",".join(outputs)}
            if a: tags.update({f"attr.{k}": v for k, v in flat_attrs(a).items()})   # MLflow tags are str-only: types are lost natively
            self.m.set_tags(tags)
    def metric(self, k, v, step=None): self.m.log_metric(k, v, step=step)
    def end(self): self.m.end_run()
    def edges(self):
        cl = self.m.tracking.MlflowClient(); out = set()
        for x in cl.search_runs([self.run.info.experiment_id], f"tags.mlflow.parentRunId = '{self.run.info.run_id}'"):
            n, t = x.info.run_name, x.data.tags
            out |= {(i, n) for i in t["inputs"].split(",") if i} | {(n, o) for o in t["outputs"].split(",") if o}
        return out
    def read_store(self):
        import mlflow
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        cl = mlflow.tracking.MlflowClient(tracking_uri=str(self.c.uri)); edges, attrs = set(), {}
        for x in cl.search_runs([e.experiment_id for e in cl.search_experiments()], max_results=50000):
            t = x.data.tags
            if "inputs" not in t: continue            # parent runs carry no lineage tags
            n = x.info.run_name
            edges |= {(i, n) for i in t["inputs"].split(",") if i} | {(n, o) for o in t["outputs"].split(",") if o}
            attrs[n] = {k[5:]: v for k, v in t.items() if k.startswith("attr.")}
        return edges, attrs
    def export(self):   # optional: MLflow2PROV -> PROV-JSON (tracker.mlflow2prov.enabled=true)
        m = getattr(self.c, "mlflow2prov", None)
        if m and m.enabled:
            from src import mlflow2prov
            self.exported = mlflow2prov.run(m.cmd, Path(m.repo).resolve(), str(self.c.uri), Path(m.out).resolve())
    def tracker_paths(self) -> list[Path]:
        paths = super().tracker_paths()
        uri = getattr(self.c, "uri", None)
        if uri:
            if str(uri).startswith("file:"):
                parsed = urlparse(str(uri))
                p = Path(parsed.path)
                if p.exists() or True:
                    paths.append(p)
            elif str(uri).startswith("sqlite:///"):
                db_path = Path(str(uri).removeprefix("sqlite:///"))
                paths.append(db_path.parent if db_path.suffix else db_path)
        m = getattr(self.c, "mlflow2prov", None)
        if m and m.enabled: paths.append(Path(m.out).resolve().parent)
        return paths
 
class WandB(Base):  # one W&B run per step; lineage = artifact use/log, read back from the runs' local datastore
    def start(self, cfg):
        import wandb
        from omegaconf import OmegaConf
        self._wandb, self.cfg = wandb, OmegaConf.to_container(cfg, resolve=True)
        self._run_dir = Path(getattr(self.c, "dir", "wandb")).resolve(); self._run_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("WANDB_DIR", str(self._run_dir))
        self.group, self.art, self.ms = f"provbench-{int(time.time() * 1000)}", {}, []
    def _init(self, job):
        return self._wandb.init(project=self.c.project, mode=self.c.mode, dir=str(self._run_dir), config=self.cfg,
                                group=self.group, job_type=job, name=job, reinit=True)
    def step(self, name, inputs, outputs):
        w, off = self._wandb, self.c.mode == "offline"; r = self._init(name)
        if self.c.mode != "offline": 
            for i in inputs:
                r.use_artifact(self.art.get(i) or w.Artifact(i, type="data") if off else f"{i}:latest")
        for o in outputs:
            a = self.art[o] = w.Artifact(o, type="data")
            with a.new_file(f"{o}.txt") as f: f.write(o)
            r.log_artifact(a)
            if not off: a.wait()
        r.finish()
    def metric(self, k, v, step=None): self.ms.append((k, v, step))   # buffered; logged in end() (no run is open between steps)
    def end(self):
        r = self._init("metrics")
        for k, v, st in self.ms: r.log({k: v}, step=st)
        r.finish()
    def edges(self):
        out = set()
        try:
            from wandb.sdk.internal import datastore
            from wandb.proto import wandb_internal_pb2 as pb2
            for f in self._run_dir.rglob("*.wandb"):
                ds = datastore.DataStore(); ds.open_for_scan(str(f)); step, ins, outs = None, set(), set()
                while (d := ds.scan_data()) is not None:
                    rec = pb2.Record(); rec.ParseFromString(d); k = rec.WhichOneof("record_type")
                    if k == "run" and rec.run.run_group == self.group and rec.run.job_type != "metrics": step = rec.run.job_type
                    elif k == "use_artifact": ins.add(rec.use_artifact.name.split(":")[0])
                    elif k == "artifact": (ins if rec.artifact.use_after_commit else outs).add(rec.artifact.name.split(":")[0])
                if step: out |= {(i, step) for i in ins} | {(step, o) for o in outs}
        except Exception as e: self.edges_source = "readback_failed"; warnings.warn(f"WandB [edges] failed with {e}")
        return out
    def tracker_paths(self): return [Path(getattr(self.c, "dir", "wandb"))]
 
# ---- Added from memory of each tool's API; UNTESTED, check versions. ----
class Flowcept(Base):
    def start(self, cfg):
        import json
        import os
        import hydra
 
        self.cfg = cfg
        self._tasks = []
        self._buffer_path = None
        self._f = None
        self._task_cls = None
 
        raw_dir = getattr(self.c, "dir", "flowcept_data")
        p = Path(raw_dir)
        if not p.is_absolute():
            p = Path(hydra.utils.get_original_cwd()) / p
        out_dir = p.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        self._run_dir = out_dir
        self._buffer_path = out_dir / "flowcept_buffer.jsonl"
 
        settings_path = out_dir / "settings.yaml"
        settings_path.write_text(
            "\n".join([
                "project:",
                "  db_flush_mode: offline",
                "  dump_buffer:",
                "    enabled: true",
                f"    path: {json.dumps(str(self._buffer_path))}",
                "mq:",
                "  enabled: false",
                "kv_db:",
                "  enabled: false",
                "databases:",
                "  mongodb:",
                "    enabled: false",
                "  lmdb:",
                "    enabled: false",
            ]) + "\n",
            encoding="utf-8",
        )
        os.environ["FLOWCEPT_SETTINGS_PATH"] = str(settings_path)
 
        try:
            from flowcept import Flowcept as F, FlowceptTask
 
            self._task_cls = FlowceptTask
            self._f = F(workflow_name="provbench").start()
        except Exception as e:
            warnings.warn(f"Flowcept try [start] failed with: {e}")
            self._f = None
            self._task_cls = None
 
    def step(self, name, inputs, outputs):
        in_list = list(inputs)
        out_list = list(outputs)
        a = self._take_attrs(name)
        self._tasks.append((name, in_list, out_list))
 
        if self._f is not None and self._task_cls is not None:
            try:
                with self._task_cls(activity_id=name, used={"inputs": in_list, **({"attrs": a} if a else {})}) as t:
                    t.end(generated={"outputs": out_list})
            except Exception as e:
                warnings.warn(f"Flowcept try [step] failed with: {e}")
 
    def end(self):
        if self._f is not None:
            try:
                self._f.stop()
            except Exception as e:
                warnings.warn(f"Flowcept try [end] failed with {e}")
 
    def edges(self):
        if self._buffer_path and self._buffer_path.exists():
            try:
                from flowcept import Flowcept as F
 
                docs = F.read_buffer_file(str(self._buffer_path))
                reconstructed = set()
                for doc in docs or []:
                    if not isinstance(doc, dict):
                        continue
                    act = doc.get("activity_id") or doc.get("custom_metadata", {}).get("activity_id")
                    used = doc.get("used", {})
                    gen = doc.get("generated", {})
                    if act:
                        for inp in used.get("inputs", []) if isinstance(used, dict) else []:
                            reconstructed.add((inp, act))
                        for out in gen.get("outputs", []) if isinstance(gen, dict) else []:
                            reconstructed.add((act, out))
                if reconstructed:
                    return reconstructed
            except Exception as e:
                warnings.warn(f"Flowcept try [edges] failed with {e}")
        return set()
 
    def read_store(self):   # UNTESTED: fresh instance, reads <dir>/flowcept_buffer.jsonl
        from flowcept import Flowcept as F
        self._buffer_path = Path(_cfg_dir(self.c, "dir", "flowcept_data")).resolve() / "flowcept_buffer.jsonl"
        attrs = {}
        for d in F.read_buffer_file(str(self._buffer_path)) or []:
            u = d.get("used") if isinstance(d, dict) else None
            if isinstance(u, dict) and d.get("activity_id") and "attrs" in u: attrs[d["activity_id"]] = flat_attrs(u["attrs"])
        return self.edges(), attrs
    def tracker_paths(self) -> list[Path]:
        if hasattr(self, "_run_dir") and self._run_dir:
            return [Path(self._run_dir)]
        return [Path(getattr(self.c, "dir", "flowcept_data"))]
        
class YProv4ML(Base):  # lineage via is_input_to/is_output_to on artifacts; read back from the PROV-JSON it writes
    def tracker_paths(self) -> list[Path]:
        return [Path(_cfg_dir(self.c, "provenance_save_dir", "prov"))]
    def start(self, cfg):
        import yprov4ml as y; self.y = y; self.d = _cfg_dir(self.c, "provenance_save_dir", "prov")
        y.start_run(prov_user_namespace="www.example.org", experiment_name="provbench", provenance_save_dir=self.d)
    def step(self, name, inputs, outputs):
        for a, kw in [(a, dict(is_input_to=f"step_{name}")) for a in inputs] + [(a, dict(is_output_to=f"step_{name}")) for a in outputs]:
            f = Path(self.d) / f"{a}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(a)
            self.y.log_artifact(a, str(f), **kw)
    def read_store(self):   # edges from every prov_*.json under the dir (works for several runs/processes); no attrs mapped yet
        self.d = _cfg_dir(self.c, "provenance_save_dir", "prov"); return self.edges(), None
    def metric(self, k, v, step=None): self.y.log_metric(k, v, step=step or 0)
    def end(self): self.y.end_run(create_graph=True, create_svg=True, crate_ro_crate=bool(getattr(self.c, "export_ro_crate", False)))
    def edges(self):
        out = set()
        for f in Path(self.d).rglob("prov_*.json"):
            d = json.load(open(f)); nm = {}
            for sec in ("entity", "activity"):
                for i, x in d.get(sec, {}).items():
                    l = x.get("prov:label"); l = l.get("$") if isinstance(l, dict) else l
                    nm[i] = (l or i.split(":")[-1]).removeprefix("step_") if sec == "activity" else (l or i.split(":")[-1])
            n = lambda i: nm.get(i, i.split(":")[-1].removeprefix("step_"))
            out |= {(n(x["prov:entity"]), n(x["prov:activity"])) for x in d.get("used", {}).values()}
            out |= {(n(x["prov:activity"]), n(x["prov:entity"])) for x in d.get("wasGeneratedBy", {}).values()}
        return out
 
class ClearML(Base):  # lineage stored as task user-properties (in_<step>/out_<step>) and read back from the Task
    def start(self, cfg):
        out_dir = Path(getattr(self.c, "dir", "clearml_data")).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
        os.environ["CLEARML_CACHE_DIR"] = str(out_dir)
        from clearml import Task
        from omegaconf import OmegaConf
        Task.set_offline(offline_mode=getattr(self, "offline", False))
        self.t = Task.init(project_name=getattr(self.c, "project", "provbench"), task_name=getattr(self.c, "task_name", "run"))
        self.t.connect(OmegaConf.to_container(cfg, resolve=True), name="cfg")
    def tracker_paths(self) -> list[Path]:
        return [Path(getattr(self.c, "dir", "clearml_data"))]
    def step(self, name, inputs, outputs):
        self.t.set_user_properties(**{f"in_{name}": ",".join(inputs), f"out_{name}": ",".join(outputs)})
    def metric(self, k, v, step=None):
        self.t.get_logger().report_scalar(title=k, series=k, value=v, iteration=0 if step is None else step)
    def end(self): self.t.flush(wait_for_uploads=True); self.t.close()
    def edges(self):
        out = set()
        try:
            if getattr(self.t, "_offline_mode", False):   # offline: no server to query; read the persisted offline session
                import json
                props = json.load(open(self.t.get_offline_mode_folder() / "task.json")).get("hyperparams", {}).get("properties", {})
                props = {k: (v.get("value") if isinstance(v, dict) else v) for k, v in props.items()}
            else:
                props = self.t.get_user_properties(value_only=True)
            for k, v in props.items():
                if k.startswith("in_"): out |= {(a, k[3:]) for a in str(v).split(",") if a}
                elif k.startswith("out_"): out |= {(k[4:], a) for a in str(v).split(",") if a}
        except Exception as e: self.edges_source = "readback_failed"; warnings.warn(f"ClearML [edges] failed with {e}")
        return out
 
class Aim(Base):
    def _repo_parent(self) -> str:
        p = Path(_cfg_dir(self.c, "repo", ".aim"))
        return str(p.parent) if p.name == ".aim" else str(p)
    def tracker_paths(self) -> list[Path]:
        return [Path(self._repo_parent())]
    def start(self, cfg):
        from aim import Run
        self._parent = self._repo_parent()
        self.r = Run(repo=self._parent)
        self.run_hash = self.r.hash
        self._steps = {}
        self.r["steps"] = self._steps
 
    def step(self, name, inputs, outputs):
        entry = {"in": list(inputs), "out": list(outputs)}
        a = self._take_attrs(name)
        if a: entry["attrs"] = a
        self._steps[name] = entry
        self.r["steps"] = self._steps
 
    def metric(self, k, v, step=None):
        self.r.track(v, name=k, step=step)
 
    def end(self):
        self.r.close()
 
    def prepare_shared(self):
        from aim import Repo
        Path(self._repo_parent()).mkdir(parents=True, exist_ok=True); Repo.from_path(self._repo_parent(), init=True)
 
    def _read(self, run_hash=None):
        from aim import Repo
        from aim.sdk.index_manager import RepoIndexManager
        repo = Repo.from_path(self._repo_parent()); im = RepoIndexManager.get_index_manager(repo)
        for h in (Path(repo.path) / "meta" / "chunks").glob("*"): im.index(h.name)    # Aim indexes lazily in a background thread; force it
        repo = Repo.from_path(self._repo_parent()); runs = [repo.get_run(run_hash)] if run_hash else list(repo.iter_runs())
        d = {}
        for r in runs:
            try: d.update(dict(r["steps"]))
            except Exception: pass
        return d
 
    def edges(self):   # read back from the repo on disk; NO fallback to in-memory state (it would score recall by construction)
        try: d = self._read(self.run_hash)
        except Exception as e: self.edges_source = "readback_failed"; warnings.warn(f"Aim [edges] failed with {e}"); return set()
        return {(i, n) for n, x in d.items() for i in x.get("in", [])} | {(n, o) for n, x in d.items() for o in x.get("out", [])}
 
    def read_store(self):
        d = self._read()
        return ({(i, n) for n, x in d.items() for i in x.get("in", [])} | {(n, o) for n, x in d.items() for o in x.get("out", [])},
                {n: flat_attrs(x["attrs"]) for n, x in d.items() if "attrs" in x})
 
 
class DVCLive(Base):  # dvclive for params/metrics + stages (deps/outs) in dvc.yaml format for lineage
    def tracker_paths(self) -> list[Path]:
        return [Path(_cfg_dir(self.c, "dir", "dvclivedir"))]
    def start(self, cfg):
        from dvclive import Live
        self.dir = Path(_cfg_dir(self.c, "dir", "dvclivedir")); self.st = {}
        self.l = Live(str(self.dir))
        self.l.log_params({k: v for k, v in cfg.items() if isinstance(v, (int, float, str))})
    def step(self, name, inputs, outputs):
        self.st[name] = {"cmd": f"python main.py steps=[{name}]", "deps": [f"{a}.art" for a in inputs], "outs": [f"{a}.art" for a in outputs]}
        at = self._take_attrs(name)
        if at: self.st[name]["meta"] = at          # `meta` is the free-form field dvc.yaml stages allow
    def metric(self, k, v, step=None):
        if step is not None: self.l.step = step
        self.l.log_metric(k, v)
    def end(self):
        self.l.end(); (self.dir / "stages.dvc.yaml").write_text(yaml.safe_dump({"stages": self.st}))
    def _stages(self): return yaml.safe_load((Path(_cfg_dir(self.c, "dir", "dvclivedir")) / "stages.dvc.yaml").read_text())["stages"]
    def edges(self):
        s = self._stages()
        return {(d[:-4], n) for n, x in s.items() for d in x["deps"]} | {(n, o[:-4]) for n, x in s.items() for o in x["outs"]}
    def read_store(self):
        s = self._stages()
        return self.edges(), {n: flat_attrs(x["meta"]) for n, x in s.items() if "meta" in x}
 
class Sacred(Base):
    def start(self, cfg):
        self.cfg, self.st, self.ms = cfg, {}, []
 
    def _sanitize_key(self, k: str) -> str:
        # Sacred restricts '.', '$', and '=' in dict keys saved to run/config storage
        return str(k).replace(".", "_").replace("$", "_").replace("=", "_")
 
    def step(self, name, inputs, outputs):
        safe_name = self._sanitize_key(name)
        self.st[safe_name] = {"in": list(inputs), "out": list(outputs)}
        a = self._take_attrs(name)
        if a: self.st[safe_name]["attrs"] = a
 
    def metric(self, k, v, step=None):
        self.ms.append((k, v, step))
 
    def end(self):
        from sacred import Experiment
        from sacred.observers import FileStorageObserver
        from omegaconf import OmegaConf
 
        cfg_dict = {}
        if self.cfg is not None:
            raw = (
                OmegaConf.to_container(self.cfg, resolve=True)
                if ("omegaconf" in type(self.cfg).__module__ or hasattr(self.cfg, "keys"))
                else dict(self.cfg)
            )
            if isinstance(raw, dict):
                cfg_dict = self._sanitize_nested(raw)
 
        ex = Experiment("provbench", interactive=True)
        ex.observers.append(FileStorageObserver(self.c.dir))
        if cfg_dict:
            ex.add_config({"cfg": cfg_dict})
 
        steps_data = self.st
        metrics_data = self.ms
 
        @ex.main
        def m(_run):
            _run.info["steps"] = steps_data
            for k, v, s in metrics_data:
                if s is None:
                    _run.log_scalar(k, v)
                else:
                    _run.log_scalar(k, v, step=s)
 
        self.run = ex.run()
 
    def _sanitize_nested(self, obj):
        if isinstance(obj, dict):
            return {self._sanitize_key(k): self._sanitize_nested(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._sanitize_nested(x) for x in obj]
        return obj
 
    def _scan(self, only=None):
        """Parse <dir>/<run_id>/info.json (Sacred keeps `run.info` there, not in run.json). Nothing comes from in-memory state."""
        d = Path(_cfg_dir(self.c, "dir", "sacred_runs")); st = {}
        for f in sorted(d.glob("*/info.json")):
            if only is not None and f.parent.name != str(only): continue
            try: st.update(json.load(open(f)).get("steps", {}))
            except Exception as e: warnings.warn(f"Sacred [scan] {f}: {e}")
        return ({(i, n) for n, x in st.items() for i in x.get("in", [])} | {(n, o) for n, x in st.items() for o in x.get("out", [])},
                {n: flat_attrs(x["attrs"]) for n, x in st.items() if "attrs" in x})
 
    def edges(self):
        e, _ = self._scan(getattr(self.run, "_id", None))
        if not e: self.edges_source = "readback_failed"
        return e
 
    def read_store(self): return self._scan()
 
class Neptune(Base):  # neptune 1.x; lineage stored as fields steps/<name>/{inputs,outputs}, fetched back from the server
    def start(self, cfg):
        out_dir = Path(getattr(self.c, "dir", "neptune_data")).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
        os.environ["NEPTUNE_DATA_DIRECTORY"] = str(out_dir)
        import neptune
        self._n = neptune; self.r = neptune.init_run(project=self.c.project, mode=self.c.mode)
        self.rid = self.r["sys/id"].fetch() if self.c.mode != "offline" else None
    def step(self, name, inputs, outputs):
        self.r[f"steps/{name}/inputs"] = ",".join(inputs); self.r[f"steps/{name}/outputs"] = ",".join(outputs)
    def metric(self, k, v, step=None): self.r[f"metrics/{k}"].append(v, step=step)
    def end(self): self.r.stop()
    def tracker_paths(self) -> list[Path]:
        return [Path(getattr(self.c, "dir", "neptune_data"))]
    def edges(self):
        if self.c.mode == "offline":   # offline data only becomes queryable after `neptune sync` to a server
            self.edges_source = "unreadable_offline"; return set()
        rr = self._n.init_run(with_id=self.rid, project=self.c.project, mode="read-only")
        d = rr["steps"].fetch(); rr.stop()
        return {(i, n) for n, x in d.items() for i in x["inputs"].split(",") if i} | {(n, o) for n, x in d.items() for o in x["outputs"].split(",") if o}
 
 
class ZenML(Base):  # builds & runs a real ZenML pipeline (one @step per step) in end(); lineage read from the ZenML store
    def __init__(self, c):   # env must be set BEFORE zenml is imported (main imports the SDK before start())
        super().__init__(c)
        import shutil
        self._bench_root = Path(_cfg_dir(c, "zenml_dir", "outputs/zenml_bench")).resolve()
        shutil.rmtree(self._bench_root / "config", ignore_errors=True)   # fresh local store per run (no stale/partial DB)
        self._bench_root.mkdir(parents=True, exist_ok=True)
        os.environ["ZENML_CONFIG_PATH"] = str(self._bench_root / "config"); os.environ.setdefault("ZENML_ANALYTICS_OPT_IN", "false")
    def start(self, cfg):
        self.steps, self.run_name = [], f"provbench_{int(time.time() * 1000)}"
        self._bench_root = Path(_cfg_dir(self.c, "zenml_dir", "outputs/zenml_bench")).resolve(); self._bench_root.mkdir(parents=True, exist_ok=True)
        os.environ["ZENML_CONFIG_PATH"] = str(self._bench_root / "config"); os.environ.setdefault("ZENML_ANALYTICS_OPT_IN", "false")
        try:
            from zenml.config.global_config import GlobalConfiguration; GlobalConfiguration._global_config = None
        except Exception as e: warnings.warn(f"ZenML [start] failed with {e}")
    def tracker_paths(self): return [getattr(self, "_bench_root", Path(_cfg_dir(self.c, "zenml_dir", "outputs/zenml_bench")))]
    def step(self, name, inputs, outputs): self.steps.append((name, list(inputs), list(outputs)))
    def end(self):   # NOTE: pipeline cost lands in end_s, not step_s
        import importlib, sys
        L = ["from typing import Annotated, Tuple", "from zenml import pipeline, step", ""]
        for k, (name, ins, outs) in enumerate(self.steps):   # ZenML needs real source files: generate a module
            ret = f'Annotated[int, "{outs[0]}"]' if len(outs) == 1 else "Tuple[" + ", ".join(f'Annotated[int, "{o}"]' for o in outs) + "]"
            L += [f'@step(name="{name}")', f"def s{k}(" + ", ".join(f"i{j}: int" for j in range(len(ins))) + f") -> {ret}:",
                  "    return " + ("1" if len(outs) == 1 else "(" + ", ".join("1" for _ in outs) + ")"), ""]
        L += [f'@pipeline(name="{self.run_name}", enable_cache=False)', "def p():", "    v = {}"]
        for k, (name, ins, outs) in enumerate(self.steps):
            L.append(f"    {', '.join(f'v[{o!r}]' for o in outs)} = s{k}(" + ", ".join(f"v[{i!r}]" for i in ins) + ")")
        gen = Path.cwd() / "zenml_gen"; gen.mkdir(exist_ok=True); (gen / "__init__.py").touch(); (gen / f"{self.run_name}.py").write_text("\n".join(L) + "\n")
        sys.path.insert(0, str(Path.cwd()))
        try: self.run = importlib.import_module(f"zenml_gen.{self.run_name}").p()
        except Exception as e: self.run = None; warnings.warn(f"ZenML [end] failed with {e}")
 
    def edges(self):
        out = set()
        try:
            from zenml.client import Client
            run = self.run or Client().get_pipeline(self.run_name).last_run
            for sn, s in Client().get_pipeline_run(run.id).steps.items():
                for v in s.inputs.values():
                    for av in (v if isinstance(v, list) else [v]): out.add((av.name, sn))
                out |= {(sn, o) for o in s.outputs}
        except Exception as e: self.edges_source = "readback_failed"; warnings.warn(f"ZenML [edges] failed with {e}")
        return out
 
class DLProv(Base):  # needs DLProv/DfAnalyzer server ($DFA_URL, default localhost:22000) + MonetDB for read-back
    def start(self, cfg):
        from dfa_lib_python.dataflow import Dataflow
        from dfa_lib_python.transformation import Transformation
        from dfa_lib_python.attribute import Attribute
        from dfa_lib_python.attribute_type import AttributeType as A
        from dfa_lib_python.set import Set
        from dfa_lib_python.set_type import SetType as S
        from dfa_lib_python.task import Task
        from dfa_lib_python.dataset import DataSet
        from dfa_lib_python.element import Element
        from src.pipelines import get_steps
        IO = {s["name"]: (s["inputs"], s["outputs"]) for s in get_steps(cfg)}   # step names must not contain "_"
        self.M = dict(Task=Task, DataSet=DataSet, Element=Element)
        self.exec, self.n, self.task = f"provbench-{time.time()}", 0, {}
        self.df = Dataflow("provbench")
        prod = {o: s for s in IO for o in IO[s][1]}   # prospective provenance declared upfront
        for s in IO:
            ins, outs = IO[s]; at = lambda: [Attribute("v", A.TEXT)]
            tf = Transformation(s)
            tf.set_sets([Set(f"i_{s}_{a}", S.INPUT, at(), dependency=prod[a]) for a in ins] +
                        [Set(f"o_{s}_{a}", S.OUTPUT, at()) for a in outs])
            self.df.add_transformation(tf)
        self.df.save()
    def step(self, name, inputs, outputs):
        M = self.M; self.n += 1
        deps = list({id(self.task[a]): self.task[a] for a in inputs}.values()) or None
        t = M["Task"](self.n, self.df, self.exec, name, dependency=deps)
        for a in inputs: t.add_dataset(M["DataSet"](f"i_{name}_{a}", [M["Element"]([a])]))
        t.begin()
        for a in outputs: t.add_dataset(M["DataSet"](f"o_{name}_{a}", [M["Element"]([a])])); self.task[a] = t
        t.end()
    def edges(self):
        import pymonetdb
        g = lambda k, d: getattr(self.c, k, d)
        cur = pymonetdb.connect(hostname=g("host", "localhost"), port=g("port", 50000), database=g("db", "dataflow_analyzer"),
                                username=g("user", "monetdb"), password=g("pw", "monetdb")).cursor()
        W = "s.df_id = (SELECT id FROM public.dataflow WHERE tag = 'provbench')"
        out = set()
        cur.execute(f"SELECT s.tag FROM public.data_set s WHERE {W}")
        for (t,) in cur.fetchall():
            k, st, a = t.split("_", 2); out.add((a, st) if k == "i" else (st, a))
        cur.execute("SELECT s.tag, p.tag FROM public.data_dependency d JOIN public.data_set s ON s.id = d.ds_id "
                    f"JOIN public.data_transformation p ON p.id = d.previous_dt_id WHERE {W}")
        for t, p in cur.fetchall(): out.add((p, t.split("_", 2)[2]))
        return out
 
class NotImpl(Base):
    """DLProv (wraps code w/ DfAnalyzer, own workflow definition) and ZenML (needs @step/@pipeline-native
    pipeline) can't be hooked via step(); they need a dedicated runner. TODO."""
    def start(self, cfg): raise NotImplementedError(self.c.name + " needs a native runner")
 
REG = {"none": NoneT, "mlflow": MLflow, "wandb": WandB, "flowcept": Flowcept, "yprov4ml": YProv4ML,
       "clearml": ClearML, "aim": Aim, "dvclive": DVCLive, "sacred": Sacred, "neptune": Neptune,
       "dlprov": DLProv, "zenml": ZenML}
def make(c, offline=False):
    """offline=True forces every tool to local-only storage (no network / no remote server)."""
    if offline:
        from omegaconf import open_dict
        with open_dict(c):
            if c.name in ("wandb", "neptune"): c.mode = "offline"
            if c.name == "mlflow": c.uri = "file:" + str(Path(str(c.dir)).resolve())
        import os; os.environ.update(WANDB_MODE="offline", NEPTUNE_MODE="offline", CLEARML_OFFLINE_MODE="1")
    t = REG[c.name](c); t.offline = offline
    return t

class JFrogML(Base):  # logs params/metrics via frogml when available; records local step lineage + attrs for offline readback
    def tracker_paths(self) -> list[Path]:
        return [Path(_cfg_dir(self.c, "dir", "jfrogml_data"))]

    def _lineage_path(self) -> Path:
        return Path(_cfg_dir(self.c, "dir", "jfrogml_data")).resolve() / "lineage.json"

    def start(self, cfg):
        from omegaconf import OmegaConf

        self.run_dir = Path(_cfg_dir(self.c, "dir", "jfrogml_data")).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.lineage_path = self.run_dir / "lineage.json"
        self.steps: dict[str, dict] = {}
        self.metrics: list[dict] = []
        self._frogml = None

        cfg_dict = (
            OmegaConf.to_container(cfg, resolve=True)
            if ("omegaconf" in type(cfg).__module__ or hasattr(cfg, "keys"))
            else dict(cfg or {})
        )
        self.cfg_dict = cfg_dict

        if getattr(self.c, "url", None):
            os.environ.setdefault("JF_URL", str(self.c.url))
        if getattr(self.c, "access_token", None):
            os.environ.setdefault("JF_ACCESS_TOKEN", str(self.c.access_token))

        if not self.offline and os.environ.get("JF_URL") and os.environ.get("JF_ACCESS_TOKEN"):
            try:
                import frogml
                self._frogml = frogml
                flat_params = {
                    str(k): v for k, v in cfg_dict.items()
                    if isinstance(v, (bool, int, float, str))
                }
                if flat_params and hasattr(frogml, "log_param"):
                    frogml.log_param(flat_params)
            except Exception as e:
                warnings.warn(f"JFrogML [start] failed with {e}")

        self._flush_local()

    def step(self, name, inputs, outputs):
        attrs = self._take_attrs(name)
        entry = {
            "inputs": [str(i) for i in inputs],
            "outputs": [str(o) for o in outputs],
        }
        if attrs is not None:
            entry["attrs"] = attrs
        self.steps[name] = entry
        self._flush_local()

    def metric(self, k, v, step=None):
        entry = {"key": str(k), "value": v, "step": step}
        self.metrics.append(entry)
        if self._frogml is not None and hasattr(self._frogml, "log_metric"):
            try:
                self._frogml.log_metric({str(k): v})
            except Exception as e:
                warnings.warn(f"JFrogML [metric] failed with {e}")

    def _flush_local(self):
        payload = {
            "project": getattr(self.c, "project", "provbench"),
            "model_id": getattr(self.c, "model_id", "provbench_model"),
            "steps": self.steps,
            "metrics": self.metrics,
        }
        self.lineage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def end(self):
        self._flush_local()

    def _parse_store(self):
        p = getattr(self, "lineage_path", None) or self._lineage_path()
        if not Path(p).exists():
            return set(), {}
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        steps = data.get("steps", {})
        edges, attrs = set(), {}
        for step_name, io in steps.items():
            for inp in io.get("inputs", []):
                edges.add((inp, step_name))
            for out_art in io.get("outputs", []):
                edges.add((step_name, out_art))
            if "attrs" in io:
                attrs[step_name] = flat_attrs(io["attrs"])
        return edges, attrs

    def edges(self):
        edges, _ = self._parse_store()
        return edges

    def read_store(self):
        return self._parse_store()


class Flyte(Base):  # records task/step data lineage, attrs, and metrics locally; optionally connects to Flyte when online
    def tracker_paths(self) -> list[Path]:
        return [Path(_cfg_dir(self.c, "dir", "flyte_data"))]

    def _lineage_path(self) -> Path:
        return Path(_cfg_dir(self.c, "dir", "flyte_data")).resolve() / "lineage.json"

    def start(self, cfg):
        from omegaconf import OmegaConf

        self.run_dir = Path(_cfg_dir(self.c, "dir", "flyte_data")).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.lineage_path = self.run_dir / "lineage.json"
        self.steps: list[dict] = []
        self.metrics: list[dict] = []
        self._flyte_mod = None

        cfg_dict = (
            OmegaConf.to_container(cfg, resolve=True)
            if ("omegaconf" in type(cfg).__module__ or hasattr(cfg, "keys"))
            else dict(cfg or {})
        )
        self.cfg_dict = cfg_dict

        if not self.offline and getattr(self.c, "endpoint", None):
            try:
                import flyte
                if hasattr(flyte, "init"):
                    flyte.init(
                        endpoint=str(self.c.endpoint),
                        project=getattr(self.c, "project", "provbench"),
                        domain=getattr(self.c, "domain", "development"),
                    )
                self._flyte_mod = flyte
            except Exception as e:
                warnings.warn(f"Flyte [start] failed with {e}")

        self._flush()

    def step(self, name, inputs, outputs):
        attrs = self._take_attrs(name)
        rec = {
            "step": str(name),
            "inputs": [str(i) for i in inputs],
            "outputs": [str(o) for o in outputs],
        }
        if attrs is not None:
            rec["attrs"] = attrs
        self.steps.append(rec)
        self._flush()

    def metric(self, k, v, step=None):
        self.metrics.append({"key": str(k), "value": v, "step": step})

    def _flush(self):
        payload = {
            "project": getattr(self.c, "project", "provbench"),
            "domain": getattr(self.c, "domain", "development"),
            "steps": self.steps,
            "metrics": self.metrics,
        }
        self.lineage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def end(self):
        self._flush()

    def _parse_store(self):
        p = getattr(self, "lineage_path", None) or self._lineage_path()
        if not Path(p).exists():
            return set(), {}
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        edges, attrs = set(), {}
        for item in data.get("steps", []):
            step_name = item.get("step")
            if not step_name:
                continue
            for inp in item.get("inputs", []):
                edges.add((inp, step_name))
            for out_art in item.get("outputs", []):
                edges.add((step_name, out_art))
            if "attrs" in item:
                attrs[step_name] = flat_attrs(item["attrs"])
        return edges, attrs

    def edges(self):
        edges, _ = self._parse_store()
        return edges

    def read_store(self):
        return self._parse_store()


class Pachyderm(Base):  # records step data lineage/commits/attrs locally; connects to python_pachyderm when online
    def tracker_paths(self) -> list[Path]:
        return [Path(_cfg_dir(self.c, "dir", "pachyderm_data"))]

    def _lineage_path(self) -> Path:
        return Path(_cfg_dir(self.c, "dir", "pachyderm_data")).resolve() / "lineage.json"

    def start(self, cfg):
        from omegaconf import OmegaConf

        self.run_dir = Path(_cfg_dir(self.c, "dir", "pachyderm_data")).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.lineage_path = self.run_dir / "lineage.json"
        self.steps: list[dict] = []
        self.metrics: list[dict] = []
        self._client = None

        cfg_dict = (
            OmegaConf.to_container(cfg, resolve=True)
            if ("omegaconf" in type(cfg).__module__ or hasattr(cfg, "keys"))
            else dict(cfg or {})
        )
        self.cfg_dict = cfg_dict

        if not self.offline and getattr(self.c, "host", None):
            try:
                import python_pachyderm

                self._client = python_pachyderm.Client(
                    host=str(self.c.host),
                    port=int(getattr(self.c, "port", 30650)),
                )
                repo_name = str(getattr(self.c, "repo", "provbench"))
                try:
                    self._client.create_repo(repo_name)
                except Exception:
                    pass
            except Exception as e:
                warnings.warn(f"Pachyderm [start] failed with {e}")

        self._flush()

    def step(self, name, inputs, outputs):
        attrs = self._take_attrs(name)
        in_list = [str(i) for i in inputs]
        out_list = [str(o) for o in outputs]
        rec = {"step": str(name), "inputs": in_list, "outputs": out_list}
        if attrs is not None:
            rec["attrs"] = attrs
        self.steps.append(rec)

        if self._client is not None:
            repo_name = str(getattr(self.c, "repo", "provbench"))
            branch = str(getattr(self.c, "branch", "master"))
            try:
                with self._client.commit(repo_name, branch) as commit:
                    payload = json.dumps(rec).encode("utf-8")
                    self._client.put_file_bytes(commit, f"/{name}.json", payload)
            except Exception as e:
                warnings.warn(f"Pachyderm [step] failed with {e}")

        self._flush()

    def metric(self, k, v, step=None):
        self.metrics.append({"key": str(k), "value": v, "step": step})

    def _flush(self):
        payload = {
            "repo": getattr(self.c, "repo", "provbench"),
            "branch": getattr(self.c, "branch", "master"),
            "steps": self.steps,
            "metrics": self.metrics,
        }
        self.lineage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def end(self):
        self._flush()
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception as e:
                warnings.warn(f"Pachyderm [end] failed with {e}")

    def _parse_store(self):
        p = getattr(self, "lineage_path", None) or self._lineage_path()
        if not Path(p).exists():
            return set(), {}
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        edges, attrs = set(), {}
        for item in data.get("steps", []):
            step_name = item.get("step")
            if not step_name:
                continue
            for inp in item.get("inputs", []):
                edges.add((inp, step_name))
            for out_art in item.get("outputs", []):
                edges.add((step_name, out_art))
            if "attrs" in item:
                attrs[step_name] = flat_attrs(item["attrs"])
        return edges, attrs

    def edges(self):
        edges, _ = self._parse_store()
        return edges

    def read_store(self):
        return self._parse_store()


class Polyaxon(Base):  # uses polyaxon.tracking when configured/online; persists local step lineage + attrs for offline readback
    def tracker_paths(self) -> list[Path]:
        return [Path(_cfg_dir(self.c, "dir", "polyaxon_data"))]

    def _lineage_path(self) -> Path:
        return Path(_cfg_dir(self.c, "dir", "polyaxon_data")).resolve() / "lineage.json"

    def start(self, cfg):
        from omegaconf import OmegaConf

        self.run_dir = Path(_cfg_dir(self.c, "dir", "polyaxon_data")).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.lineage_path = self.run_dir / "lineage.json"
        self.steps: list[dict] = []
        self.metrics: list[dict] = []
        self._tracking = None

        cfg_dict = (
            OmegaConf.to_container(cfg, resolve=True)
            if ("omegaconf" in type(cfg).__module__ or hasattr(cfg, "keys"))
            else dict(cfg or {})
        )
        self.cfg_dict = cfg_dict

        if getattr(self.c, "host", None):
            os.environ.setdefault("POLYAXON_HOST", str(self.c.host))

        if not self.offline and (getattr(self.c, "host", None) or os.environ.get("POLYAXON_HOST")):
            try:
                from polyaxon import tracking

                tracking.init(
                    project=getattr(self.c, "project", None),
                    is_new=True,
                )
                flat_inputs = {
                    str(k): v for k, v in cfg_dict.items()
                    if isinstance(v, (bool, int, float, str))
                }
                if flat_inputs and hasattr(tracking, "log_inputs"):
                    tracking.log_inputs(flat_inputs)
                self._tracking = tracking
            except Exception as e:
                warnings.warn(f"Polyaxon [start] failed with {e}")

        self._flush()

    def step(self, name, inputs, outputs):
        attrs = self._take_attrs(name)
        in_list = [str(i) for i in inputs]
        out_list = [str(o) for o in outputs]
        rec = {"step": str(name), "inputs": in_list, "outputs": out_list}
        if attrs is not None:
            rec["attrs"] = attrs
        self.steps.append(rec)
        self._flush()

    def metric(self, k, v, step=None):
        entry = {"key": str(k), "value": v, "step": step}
        self.metrics.append(entry)
        if self._tracking is not None and hasattr(self._tracking, "log_metrics"):
            try:
                payload = {str(k): v}
                if step is not None:
                    self._tracking.log_metrics(payload, step=step)
                else:
                    self._tracking.log_metrics(payload)
            except Exception as e:
                warnings.warn(f"Polyaxon [metric] failed with {e}")

    def _flush(self):
        payload = {
            "project": getattr(self.c, "project", "provbench"),
            "steps": self.steps,
            "metrics": self.metrics,
        }
        self.lineage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def end(self):
        self._flush()
        if self._tracking is not None and hasattr(self._tracking, "end"):
            try:
                self._tracking.end()
            except Exception as e:
                warnings.warn(f"Polyaxon [end] failed with {e}")

    def _parse_store(self):
        p = getattr(self, "lineage_path", None) or self._lineage_path()
        if not Path(p).exists():
            return set(), {}
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        edges, attrs = set(), {}
        for item in data.get("steps", []):
            step_name = item.get("step")
            if not step_name:
                continue
            for inp in item.get("inputs", []):
                edges.add((inp, step_name))
            for out_art in item.get("outputs", []):
                edges.add((step_name, out_art))
            if "attrs" in item:
                attrs[step_name] = flat_attrs(item["attrs"])
        return edges, attrs

    def edges(self):
        edges, _ = self._parse_store()
        return edges

    def read_store(self):
        return self._parse_store()


class ChapmanFineGrained(Base):  # records fine-grained step data provenance + attrs locally for offline capture and readback
    def tracker_paths(self) -> list[Path]:
        return [Path(_cfg_dir(self.c, "dir", "chapman_prov"))]

    def _prov_path(self) -> Path:
        return Path(_cfg_dir(self.c, "dir", "chapman_prov")).resolve() / "fine_grained_prov.json"

    def start(self, cfg):
        from omegaconf import OmegaConf

        self.run_dir = Path(_cfg_dir(self.c, "dir", "chapman_prov")).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.prov_path = self.run_dir / "fine_grained_prov.json"
        self.records: list[dict] = []
        self.metrics: list[dict] = []

        cfg_dict = (
            OmegaConf.to_container(cfg, resolve=True)
            if ("omegaconf" in type(cfg).__module__ or hasattr(cfg, "keys"))
            else dict(cfg or {})
        )
        self.cfg_dict = cfg_dict
        self._flush()

    def step(self, name, inputs, outputs):
        attrs = self._take_attrs(name)
        in_list = [str(i) for i in inputs]
        out_list = [str(o) for o in outputs]
        rec = {
            "step": str(name),
            "inputs": in_list,
            "outputs": out_list,
            "granularity": "fine-grained-step",
        }
        if attrs is not None:
            rec["attrs"] = attrs
        self.records.append(rec)
        self._flush()

    def metric(self, k, v, step=None):
        self.metrics.append({"key": str(k), "value": v, "step": step})

    def _flush(self):
        payload = {
            "model": "chapman_fine_grained",
            "records": self.records,
            "metrics": self.metrics,
        }
        self.prov_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def end(self):
        self._flush()

    def _parse_store(self):
        p = getattr(self, "prov_path", None) or self._prov_path()
        if not Path(p).exists():
            return set(), {}
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        edges, attrs = set(), {}
        for rec in data.get("records", []):
            step_name = rec.get("step")
            if not step_name:
                continue
            for inp in rec.get("inputs", []):
                edges.add((inp, step_name))
            for out_art in rec.get("outputs", []):
                edges.add((step_name, out_art))
            if "attrs" in rec:
                attrs[step_name] = flat_attrs(rec["attrs"])
        return edges, attrs

    def edges(self):
        edges, _ = self._parse_store()
        return edges

    def read_store(self):
        return self._parse_store()


REG = {"none": NoneT, "mlflow": MLflow, "wandb": WandB, "flowcept": Flowcept, "yprov4ml": YProv4ML,
       "clearml": ClearML, "aim": Aim, "dvclive": DVCLive, "sacred": Sacred, "neptune": Neptune,
       "dlprov": DLProv, "zenml": ZenML, "jfrogml": JFrogML, "flyte": Flyte, "pachyderm": Pachyderm, 
       "polyaxon": Polyaxon,"chapman": ChapmanFineGrained}
def make(c, offline=False):
    """offline=True forces every tool to local-only storage (no network / no remote server)."""
    if offline:
        from omegaconf import open_dict
        with open_dict(c):
            if c.name in ("wandb", "neptune"): c.mode = "offline"
            if c.name == "mlflow": c.uri = "file:" + str(Path(str(c.dir)).resolve())
        import os; os.environ.update(WANDB_MODE="offline", NEPTUNE_MODE="offline", CLEARML_OFFLINE_MODE="1")
    t = REG[c.name](c); t.offline = offline
    return t


# Static capabilities per tool (from my knowledge of each tool's docs; VERIFY before publishing results).
# streams_online: can send data to a remote/live backend during the run. True / False / "partial".
CAPS = {
    "none":     dict(streams_online=False,     w3c_prov=False,     ro_crate=False, openlineage=False),
    "mlflow":   dict(streams_online=True,      w3c_prov=False,     ro_crate=False, openlineage=False),
    "wandb":    dict(streams_online=True,      w3c_prov=False,     ro_crate=False, openlineage=False),
    "clearml":  dict(streams_online=True,      w3c_prov=False,     ro_crate=False, openlineage=False),
    "aim":      dict(streams_online=True,      w3c_prov=False,     ro_crate=False, openlineage=False),
    "dvclive":  dict(streams_online="partial", w3c_prov=False,     ro_crate=False, openlineage=False),  # dvclive -> DVC Studio
    "neptune":  dict(streams_online=True,      w3c_prov=False,     ro_crate=False, openlineage=False),
    "flowcept": dict(streams_online=True,      w3c_prov="partial", ro_crate=False, openlineage=False),  # MQ streaming, PROV-compatible schema
    "yprov4ml": dict(streams_online=False,     w3c_prov=True,      ro_crate=True,  openlineage=False),  # PROV-JSON, optional RO-Crate
    "dlprov":   dict(streams_online=True,      w3c_prov=True,      ro_crate=False, openlineage=False),  # DfAnalyzer REST; PROV export script
    "sacred":   dict(streams_online=True,      w3c_prov=False,     ro_crate=False, openlineage=False),  # e.g. MongoObserver
    "zenml":    dict(streams_online=True,      w3c_prov=False,     ro_crate=False, openlineage=False),  # ZenML server
    "jfrogml": dict(streams_online=True, w3c_prov=False, ro_crate=False, openlineage=False),
    "flyte": dict(streams_online=True, w3c_prov=False, ro_crate=False, openlineage=False),
    "pachyderm": dict(streams_online=True, w3c_prov=False, ro_crate=False, openlineage=False),
    "polyaxon": dict(streams_online=True, w3c_prov=False, ro_crate=False, openlineage=False),
    "chapman": dict(streams_online=False, w3c_prov=False, ro_crate=False, openlineage=False),
}

# SDK module imported (timed separately as cold-start import cost before start())
IMPORTS = {"mlflow": "mlflow", "wandb": "wandb", "clearml": "clearml", "aim": "aim", "dvclive": "dvclive",
           "neptune": "neptune", "flowcept": "flowcept", "yprov4ml": "yprov4ml", "sacred": "sacred",
           "zenml": "zenml", "dlprov": "dfa_lib_python", "jfrogml": "frogml","flyte": "flyte", 
           "pachyderm": "python_pachyderm","polyaxon": "polyaxon",}