"""CPU accounting for tracker overhead (complements wall time).

Wall time hides two things: background threads that burn CPU while the pipeline sleeps (async flushers, file
watchers) and helper *processes* the SDK spawns (e.g. wandb-core, local servers). CpuMeter counts, per lifecycle phase:
  own     user+sys CPU of this process, all threads (os.times)
  child   CPU of descendant processes = reaped children (os.times) + still-alive descendants (psutil)
Limits: daemons that double-fork away from the process tree are not seen; children that exit *and* are never waited
for are lost; CPU of other machines (remote servers) is out of scope. Values are CPU-seconds, so cpu_s / wall_s > 1
means real parallelism and << 1 means the tool mostly waits.

    meter = CpuMeter()
    with meter.phase("import"): importlib.import_module(...)
    with meter.phase("start"):  tracker.start(cfg)
    with meter.phase("step"):                       # wrap the WHOLE step loop once (cheap; no per-step psutil calls)
        for s in steps:
            with meter.paused(): out = run_step(s)  # pipeline compute is excluded, as for wall time
            tracker.step(...)
    with meter.phase("end"):    tracker.end()
    row.update(meter.report())                      # cpu_import_s, cpu_start_s, cpu_step_s, cpu_end_s, cpu_s, ...
"""
import os, sys, time
from contextlib import contextmanager

try:
    import psutil
except ImportError:          # degrade to own-process + reaped children only
    psutil = None

PHASES = ("import", "start", "step", "end", "query")


def _alive_children_cpu(proc):
    """{pid: user+sys seconds} of all live descendants."""
    out = {}
    if psutil is None: return out
    try: kids = proc.children(recursive=True)
    except Exception: return out
    for k in kids:
        try: t = k.cpu_times(); out[k.pid] = t.user + t.system
        except Exception: pass      # exited between listing and reading
    return out


class CpuMeter:
    def __init__(self):
        self.proc = psutil.Process() if psutil else None
        t = os.times()
        self._reaped0 = t.children_user + t.children_system
        self._base = _alive_children_cpu(self.proc)            # descendants that already existed: not ours to count
        self.own = {p: 0.0 for p in PHASES}; self.child = {p: 0.0 for p in PHASES}; self.wall = {p: 0.0 for p in PHASES}
        self._open = None; self._paused = 0

    # ---- snapshots -------------------------------------------------------------------------------------------------
    def _snap(self, full):
        """(own_cpu, child_cpu). `full` also walks live descendants (ms-level cost); the light form is a single os.times()."""
        t = os.times(); own = t.user + t.system
        child = (t.children_user + t.children_system) - self._reaped0
        if full:
            live = _alive_children_cpu(self.proc)
            child += sum(max(0.0, c - self._base.get(pid, 0.0)) for pid, c in live.items())
        return own, child

    # ---- phases ----------------------------------------------------------------------------------------------------
    @contextmanager
    def phase(self, name):
        if name not in PHASES: raise ValueError(f"phase must be one of {PHASES}")
        o0, c0 = self._snap(True); w0 = time.perf_counter(); self._open = [name, o0, c0, w0]
        try: yield self
        finally:
            o1, c1 = self._snap(True)
            self.own[name] += o1 - self._open[1]; self.child[name] += c1 - self._open[2]
            self.wall[name] += time.perf_counter() - w0; self._open = None

    @contextmanager
    def paused(self):
        """Exclude pipeline compute from the open phase. Only the CALLING thread's CPU is subtracted (time.thread_time),
        so tracker helper threads / processes that work while the pipeline computes still count (that overlap is
        exactly the overhead of async trackers). Cheap enough to call every step."""
        if self._open is None: yield; return
        name = self._open[0]; t0 = time.thread_time(); w0 = time.perf_counter()
        try: yield
        finally:
            self.own[name] -= time.thread_time() - t0; self.wall[name] -= time.perf_counter() - w0

    # ---- report ----------------------------------------------------------------------------------------------------
    def report(self):
        r = {f"cpu_{p}_s": max(0.0, self.own[p] + self.child[p]) for p in PHASES if self.wall[p] or self.own[p]}
        tot = sum(r.values()); wall = sum(self.wall.values())
        r["cpu_s"] = tot
        r["cpu_child_s"] = max(0.0, sum(self.child.values()))                 # share spent in helper processes
        r["cpu_util"] = tot / wall if wall > 0 else 0.0                       # CPU-seconds per wall-second inside the phases
        r["rss_peak_b"] = _peak_rss()
        return r


def _peak_rss():
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(v if sys.platform == "darwin" else v * 1024)           # macOS: bytes, Linux: KiB
    except Exception:
        return 0
