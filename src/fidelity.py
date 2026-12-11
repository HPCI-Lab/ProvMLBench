"""Capture-fidelity probes. Replaces "recall of the DAG the adapter itself wrote" with a ladder of tests that
discriminate between tools. Every level reports a value in [0,1] or a status:
  not_supported  the adapter cannot read this tool's persisted store (or has no attribute support): NOT scored as 0
  not_evaluated  readback failed / returned nothing (tool-or-reader unknown): excluded from comparisons, never 0.0
  error          scenario crashed (message kept)

  readback    edge/node recall + false links via the adapter's live edges()          (the old metric; tests storage+readback)
  store       same edges, read by a FRESH instance from disk only (gap to `readback` = in-memory leakage)
  attr_value  typed step attributes + SHA-256 of the real artifact bytes, compared as strings
  attr_type   same, but value AND type must survive (int/float/bool/str/list/dict)
  abort       a step raises mid-run, end() is called: edges of the steps up to the failure + failure flag recovered
  crash       process hard-killed (os._exit, no end(), no atexit) after k steps: edges of the k steps recovered
  multiproc   K concurrent processes, one shared store, disjoint sub-DAGs: union of edges recovered

Ground truth and hashes are produced here by the harness from real arrays, not by the adapters.
usage: python -m src.fidelity [--trackers dvclive,sacred,...] [--out results_fidelity] [--steps 12] [--workers 4]"""
import argparse, hashlib, json, math, multiprocessing as mp, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAN = float("nan")
PRIMARY = ["store", "attr_type", "abort", "crash", "multiproc"]      # levels averaged into fidelity_score


# ---- independent ground truth ---------------------------------------------------------------------------------------
def make_truth(n=12, size=64, seed=0, prefix=""):
    """Steps with typed attributes; artifact hashes are computed here from the real bytes."""
    rng = np.random.default_rng(seed); steps = []
    for i in range(n):
        ins = [f"{prefix}a{i-1:03d}"] if i else []
        if i > 2: ins = sorted(set(ins + [f"{prefix}a{int(rng.integers(0, i-1)):03d}"]))
        out = f"{prefix}a{i:03d}"; arr = rng.random(size)
        steps.append(dict(name=f"{prefix}s{i:03d}", inputs=ins, outputs=[out], attrs={
            "params": {"n_in": len(ins), "lr": 0.1 * (i + 1), "shuffle": bool(i % 2), "tag": f"run-{i}",
                       "dims": [size, i], "nested": {"k": i}},
            "sha256": {out: hashlib.sha256(arr.tobytes()).hexdigest()}, "status": "ok"}))
    return steps

def edges_of(steps): return {(i, s["name"]) for s in steps for i in s["inputs"]} | {(s["name"], o) for s in steps for o in s["outputs"]}
def flat(d, pre=""):
    out = {}
    for k, v in d.items(): out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out


# ---- scoring (pure functions) -----------------------------------------------------------------------------------------
def score_edges(truth, got, source="lib"):
    """Edge/node recall + false links. Returns status=not_evaluated (NaN, never 0.0) when the readback is not valid evidence:
    edges_source != "lib" or nothing came back. Use this in the main runner too."""
    if source != "lib" or not got:
        return dict(status="not_evaluated", reason=source if source != "lib" else "empty_readback", edge_recall=NAN, node_recall=NAN, false_links=NAN)
    nodes = lambda E: {x for e in E for x in e}
    return dict(status="ok", edge_recall=len(truth & got) / len(truth), node_recall=len(nodes(truth) & nodes(got)) / len(nodes(truth)),
                false_links=len(got - truth))

def _same(g, w):   # recursive: value and type
    if type(g) is not type(w): return False
    if isinstance(w, (list, tuple)): return len(g) == len(w) and all(_same(a, b) for a, b in zip(g, w))
    if isinstance(w, dict): return g.keys() == w.keys() and all(_same(g[k], w[k]) for k in w)
    return g == w

def score_attrs(truth_steps, got):
    """got = {step: {flat_key: value}}; missing step/key counts as lost. -> (value_recall, type_recall)"""
    tot = val = exact = 0
    for s in truth_steps:
        g = got.get(s["name"], {})
        for k, w in flat(s["attrs"]).items():
            tot += 1
            if k in g: val += str(g[k]) == str(w); exact += _same(g[k], w)
    return val / tot, exact / tot


# ---- running one tracker ----------------------------------------------------------------------------------------------
def make_tracker(name, workdir):
    from omegaconf import OmegaConf
    from src.trackers import make
    if not OmegaConf.has_resolver("hydra"): OmegaConf.register_new_resolver("hydra", lambda k: os.getcwd())
    c = OmegaConf.load(ROOT / "conf" / "tracker" / f"{name}.yaml"); OmegaConf.set_struct(c, False)
    c.dir = str(workdir)
    if name == "mlflow": c.uri = "file:" + str(workdir)
    if name == "zenml": c.zenml_dir = str(workdir)
    return make(OmegaConf.create(OmegaConf.to_container(c, resolve=True)), offline=True)

def _cfg():
    from omegaconf import OmegaConf
    return OmegaConf.create({"seed": 0, "pipeline": {"name": "fidelity"}})

def _lifecycle(t, steps, fail_at=None, crash_after=None, end=True):
    t.start(_cfg())
    try:
        for i, s in enumerate(steps):
            if crash_after is not None and i == crash_after: os._exit(137)          # scheduler kill: no end(), no atexit
            at = {**s["attrs"], "status": "failed"} if i == fail_at else s["attrs"]
            t.step_attrs(s["name"], at); t.step(s["name"], s["inputs"], s["outputs"])
            if i == fail_at: raise RuntimeError("injected failure")
    finally:
        if end: t.end()

def _worker(name, workdir, steps, mode, k):             # runs in a spawned process
    sys.path.insert(0, str(ROOT)); t = make_tracker(name, workdir)
    try:
        if mode == "crash": _lifecycle(t, steps, crash_after=k, end=False)
        elif mode == "abort":
            try: _lifecycle(t, steps, fail_at=k)
            except RuntimeError: pass
        else: _lifecycle(t, steps)
    except Exception: traceback.print_exc(); os._exit(1)

def _spawn(name, workdir, jobs):
    ctx = mp.get_context("spawn"); ps = [ctx.Process(target=_worker, args=(name, str(workdir), *j)) for j in jobs]
    [p.start() for p in ps]; [p.join(180) for p in ps]; [p.kill() for p in ps if p.is_alive()]
    return [p.exitcode for p in ps]

def _store(name, workdir):
    """(edges, attrs|None) read from disk by a fresh instance; None = adapter cannot read its store; a store that was never
    written (FileNotFoundError, e.g. tool persists only in end() and the process was killed) is an EMPTY store, i.e. real loss."""
    try: return make_tracker(name, workdir).read_store()
    except FileNotFoundError: return set(), {}


def run_tracker(name, n=12, workers=4):
    res, T = {}, make_truth(n); tmp = Path(tempfile.mkdtemp(prefix=f"fid_{name}_"))
    prev = os.getcwd(); os.chdir(tmp)       # run outside any git repo: DVCLive & co. otherwise open (and may choke on) the project's .git
    def lvl(key, fn):
        try: res[key] = fn()
        except ImportError as e: res[key] = dict(status="error", reason=f"import failed: {e}")
        except Exception as e: res[key] = dict(status="error", reason=f"{type(e).__name__}: {e}"); traceback.print_exc()
    def unsupported(): return dict(status="not_supported", value=NAN)

    # --- readback (live, old metric) + store + attributes: one full run -------------------------------------------------
    def full():
        w = tmp / "full"; t = make_tracker(name, w); _lifecycle(t, T)
        live = score_edges(edges_of(T), t.edges(), t.edges_source); res["readback"] = {**live, "value": live["edge_recall"]}
        st = _store(name, w)
        if st is None:
            res["store"] = res["attr_value"] = res["attr_type"] = unsupported(); return
        r = score_edges(edges_of(T), st[0]); res["store"] = {**r, "value": r["edge_recall"]}
        if st[1] is None: res["attr_value"] = res["attr_type"] = unsupported(); return
        if not st[0]: res["attr_value"] = res["attr_type"] = dict(status="not_evaluated", reason="empty_store", value=NAN); return
        v, e = score_attrs(T, st[1]); res["attr_value"] = dict(status="ok", value=v); res["attr_type"] = dict(status="ok", value=e)
    lvl("_full", full)
    err = res.pop("_full", None)                      # only set if the scenario itself raised
    for k in ("readback", "store", "attr_value", "attr_type"): res.setdefault(k, err or dict(status="error", reason="scenario crashed"))

    ok = res["store"].get("status") == "ok"      # a reader that cannot read a CLEAN run is no evidence about failure cases
    unval = lambda: dict(status="not_evaluated", reason="reader_unvalidated", value=NAN)

    # --- abort: exception at step f, end() still runs ---------------------------------------------------------------------
    def abort():
        w = tmp / "abort"; f = n // 2        # own process: Flowcept/yProv4ML keep global state that leaks between in-process runs
        code = _spawn(name, w, [(T, "abort", f)])
        if code != [0]: return dict(status="error", reason=f"worker exit {code}")
        st = _store(name, w)
        if st is None: return unsupported()
        r = score_edges(edges_of(T[:f + 1]), st[0]); flag = NAN
        if st[1] is not None: flag = float(str(st[1].get(T[f]["name"], {}).get("status")) == "failed")
        return {**r, "value": r["edge_recall"], "failure_flagged": flag}
    lvl("abort", abort if ok else unval)

    # --- crash: hard kill after k steps -------------------------------------------------------------------------------------
    def crash():
        w = tmp / "crash"; k = n // 2; code = _spawn(name, w, [(T, "crash", k)])
        if code != [137]: return dict(status="error", reason=f"worker exit {code} (expected 137)")
        st = _store(name, w)
        if st is None: return unsupported()
        r = score_edges(edges_of(T[:k]), st[0]) if st[0] else dict(status="ok", edge_recall=0.0, node_recall=0.0, false_links=0)   # nothing durable = 0.0
        return {**r, "value": r["edge_recall"], "exit_codes": code}
    lvl("crash", crash if ok else unval)

    # --- multi-process: K workers, one shared store ---------------------------------------------------------------------------
    def multiproc():
        w = tmp / "mp"; make_tracker(name, w).prepare_shared(); subs = [make_truth(max(4, n // 2), prefix=f"w{r}_", seed=r) for r in range(workers)]
        code = _spawn(name, w, [(s, "full", None) for s in subs])
        if all(c != 0 for c in code): return dict(status="error", reason=f"all workers failed {code}")
        st = _store(name, w)
        if st is None: return unsupported()
        want = set().union(*[edges_of(s) for s in subs])
        r = score_edges(want, st[0]) if st[0] else dict(status="ok", edge_recall=0.0, node_recall=0.0, false_links=0)
        return {**r, "value": r["edge_recall"], "exit_codes": code, "workers": workers}
    lvl("multiproc", multiproc if ok else unval)

    vals = [res[k]["value"] for k in PRIMARY if res.get(k, {}).get("status") == "ok" and not math.isnan(res[k].get("value", NAN))]
    out = dict(tracker=name, levels=res, fidelity_score=sum(vals) / len(vals) if vals else NAN, levels_scored=len(vals), levels_total=len(PRIMARY))
    os.chdir(prev)
    if os.environ.get("FID_KEEP"): print("kept", tmp)      # inspect the store files of every scenario
    else: shutil.rmtree(tmp, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trackers", default="yprov4ml,flowcept")
    ap.add_argument("--out", default="results_fidelity"); ap.add_argument("--steps", type=int, default=12); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    for name in a.trackers.split(","):
        t0 = time.time(); r = run_tracker(name, a.steps, a.workers); r["seconds"] = time.time() - t0
        json.dump(r, open(out / f"{name}.json", "w"), indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else str(x))
        print(f"{name:10s} score={r['fidelity_score']:.2f} ({r['levels_scored']}/{r['levels_total']})  " +
              "  ".join(f"{k}={v.get('value', NAN):.2f}" if v.get("status") == "ok" else f"{k}={v['status']}" for k, v in r["levels"].items()))

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT)); main()