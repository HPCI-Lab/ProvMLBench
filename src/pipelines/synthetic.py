"""Synthetic DAG with N steps; each step makes one artifact a{i} from up to `fanin` earlier artifacts."""
import time, numpy as np

def build(cfg):
    p = cfg.pipeline; rng = np.random.default_rng(cfg.seed); out = []
    for i in range(p.n_steps):
        ins = set()
        if i: ins = {i - 1} | (set(rng.choice(i - 1, min(i - 1, int(rng.integers(0, p.fanin))), replace=False).tolist()) if i > 1 else set())
        out.append(dict(name=f"s{i:03d}", fn="src.pipelines.synthetic.work",
                        inputs=[f"a{j:03d}" for j in sorted(ins)], outputs=[f"a{i:03d}"]))
    return out

def work(cfg, a, t, spec):
    p = cfg.pipeline; i = int(spec["name"][1:]); time.sleep(p.work_ms / 1000)
    arr = np.full(p.size, (sum(float(x[0]) for x in a.values()) + 1) % 1.0)
    if i % p.metric_every == 0: t.metric(f"m_{spec['name']}", float(arr[0]), i)
    return {spec["outputs"][0]: arr}
