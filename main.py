from pathlib import Path
import json, hashlib, shutil
import os
import time, importlib, statistics
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
import subprocess, warnings, sys
from hydra.types import RunMode
import inspect
from src import pipelines, trackers, compliance
from src.cpu import CpuMeter
from src.fidelity import score_edges

def dsize(p):
    path = Path(p)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def tracker_target_path(cfg: DictConfig, root: str) -> Path:
    tracker_dir = getattr(cfg.tracker, "dir", None)
    if tracker_dir:
        p = Path(tracker_dir)
        return p if p.is_absolute() else Path(root) / p
    return Path(os.getcwd())

def resolve_tracker_paths(tracker, root: str) -> list[Path]:
    raw_paths = tracker.tracker_paths() if hasattr(tracker, "tracker_paths") else []
    fallback = getattr(tracker.c, "dir", None)
    if not raw_paths and fallback:
        raw_paths = [Path(fallback)]

    resolved = []
    seen = set()
    for p in raw_paths:
        path = Path(p)
        full = (path if path.is_absolute() else Path(root) / path).resolve()
        if full not in seen:
            seen.add(full)
            resolved.append(full)
    return resolved


def total_dsize(paths: list[Path]) -> int:
    return sum(dsize(p) for p in paths)

def reset_inprocess_state():
    """Sweeps run all jobs in ONE process, but clear.sh deletes mlruns/.aim between jobs: drop cached handles to them."""
    import gc, sys
    gc.collect()   # let finalizers (e.g. aim's rocksdb flush) run while their dirs still exist
    if "mlflow" in sys.modules:
        try:
            import mlflow
            while mlflow.active_run(): mlflow.end_run()
        except Exception: pass
        try:
            from mlflow.tracking._tracking_service import utils as u
            for o in (u, getattr(u, "_tracking_store_registry", None)):
                for n in dir(o):
                    f = getattr(o, n, None)
                    if hasattr(f, "cache_clear"): f.cache_clear()
            reg = getattr(u, "_tracking_store_registry", None)
            if reg is not None and hasattr(reg, "_cache"): reg._cache.clear()
        except Exception: pass

@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    root = hydra.utils.get_original_cwd()
    out = Path(HydraConfig.get().runtime.output_dir)
    d = OmegaConf.to_container(cfg, resolve=True); d.pop("resume", None)
    done = Path(root) / "results_done" / (hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest() + ".json")
    if cfg.resume and done.exists():   # already finished + saved: skip (before clear/tracker init), reuse saved result
        out.mkdir(parents=True, exist_ok=True); shutil.copy(done, out / "results.json")
        print(f"[resume] skipping completed run {done.stem}: {cfg.tracker.name} {cfg.pipeline.name}"); return
    if HydraConfig.get().mode == RunMode.MULTIRUN and not os.environ.get("BENCH_CHILD"):
        # one fresh process per sweep job: clear.sh deletes mlruns/.aim between jobs, which breaks SDK state cached in a shared process
        cmd = [sys.executable, str(Path(root) / "main.py"), *HydraConfig.get().overrides.task, f"hydra.run.dir={out}"]
        subprocess.run(cmd, cwd=root, check=True, env={**os.environ, "BENCH_CHILD": "1"}); return
    if cfg.clear:
        reset_inprocess_state()
    if cfg.clear:   # fresh tmp dirs before EVERY job (also inside -m sweeps); clear.sh must not delete outputs/ or multirun/
        sc = Path(root) / cfg.clear_script
        if sc.exists(): subprocess.run(["bash", str(sc)], cwd=root, check=False)
        else: warnings.warn(f"{sc} not found; skipping clear")
    out.mkdir(parents=True, exist_ok=True)
    t = trackers.make(cfg.tracker, bool(cfg.offline))
    target_paths = resolve_tracker_paths(t, root)

    meter = CpuMeter()                                   # create before the first import of the tracker SDK
    
    pc = time.perf_counter
    before_b = total_dsize(target_paths)
    t0 = pc()
    with meter.phase("import"):                       # your existing timed import
        # cold start, split: SDK import (cold, once) vs tracker init (start())
        mod = trackers.IMPORTS.get(cfg.tracker.name)
        if mod: 
            importlib.import_module(mod)
    import_s = pc() - t0

    c0 = pc()
    with meter.phase("start"):  
        t.start(cfg); 
    start_s = pc() - c0

    # steady state: time only the tracker calls made during the pipeline
    st_t, m_t = [], []
    def timed(f, acc):
        def g(*a, **k):
            x = pc(); r = f(*a, **k); acc.append(pc() - x); return r
        return g
    t.step, t.metric = timed(t.step, st_t), timed(t.metric, m_t)
    loop0 = pc()

    a, truth, sp = {}, set(), pipelines.get_steps(cfg)

    with meter.phase("step"):  
        for st in sp:
            s, i, o = st["name"], st["inputs"], st["outputs"]
            a.update(hydra.utils.get_method(st["fn"])(cfg, {k: a[k] for k in i}, t, st))
            with meter.paused(): 
                t.step(s, i, o)
            truth |= {(x, s) for x in i} | {(s, y) for y in o}

    loop_s = pc() - loop0
    e0 = pc()
    with meter.phase("end"):    
        t.end()
    end_s = pc() - e0
    wall = pc() - t0
    step_s = sum(st_t) + sum(m_t)

    q0 = time.perf_counter()
    with meter.phase("query"):  
        got = t.edges()
    q = time.perf_counter() - q0

    x0 = pc(); t.export(); export_s = pc() - x0   # optional export step, not part of tracker overhead
    after_paths = resolve_tracker_paths(t, root)
    after_b = total_dsize(after_paths)
    storage_b = max(0, after_b - before_b)

    tp = len(got & truth)
    truth_nodes = {n for e in truth for n in e}
    matched_nodes = {n for e in (got & truth) for n in e} & truth_nodes

    res = dict(
        tracker=cfg.tracker.name,
        wall_s=wall, import_s=import_s, start_s=start_s, end_s=end_s,
        first_step_s=st_t[0] if st_t else 0.0, step_median_ms=1e3 * statistics.median(st_t[1:] or st_t or [0.0]),
        step_s=step_s, compute_s=loop_s - step_s,   # step_s = tracker time in step()+metric(); compute_s = pipeline work
        query_s=q,
        edge_recall=tp / len(truth),
        false_links=len(got - truth),
        node_recall=len(matched_nodes) / len(truth_nodes),
        storage_b=storage_b,
        loc=len(inspect.getsource(type(t)).splitlines()),
        report=a.get("report"), edges_source=getattr(t, "edges_source", "lib"), export_s=export_s, exported=bool(getattr(t, "exported", False)),
        pipeline=cfg.pipeline.name, offline=bool(cfg.offline), n_steps=len(sp),
    )
    caps = trackers.CAPS.get(cfg.tracker.name, {})   # static, declared
    res.update({(k if k == "streams_online" else k + "_declared"): v for k, v in caps.items()})
    res.update({f"p_{k}": v for k, v in OmegaConf.to_container(cfg.pipeline).items() if k not in ("steps", "builder", "name")})
    res.update(compliance.check(after_paths))         # measured from the files the tool wrote
    res.update(meter.report())                           # cpu_*_s, cpu_s, cpu_child_s, cpu_util, rss_peak_b
    out.mkdir(parents=True, exist_ok=True)   # one results.json per job, in its own Hydra dir (never overwritten)
    res["job_dir"] = str(out)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    done.parent.mkdir(parents=True, exist_ok=True); shutil.copy(out / "results.json", done)   # completion marker, written last
    print(res)


if __name__ == "__main__":
    main()