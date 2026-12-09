"""Pipeline steps. IO = ground-truth lineage graph."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import datasets


def raw(cfg, a, t, spec=None):
    d = datasets.MNIST(cfg.data_dir, download=True); n = cfg.subset
    return {"raw": (d.data[:n].numpy(), d.targets[:n].numpy())}

def clean(cfg, a, t, spec=None):
    x, y = a["raw"]; keep = x.reshape(len(x), -1).sum(1) > 0
    return {"clean": (x[keep].astype("float32") / 255, y[keep])}

def join(cfg, a, t, spec=None):
    x, y = a["clean"]; ids = np.arange(len(x))
    meta = pd.DataFrame({"id": ids, "intensity": x.reshape(len(x), -1).mean(1)})
    return {"features": (x, pd.DataFrame({"id": ids, "y": y}).merge(meta, on="id"))}

def patchify(cfg, a, t, spec=None):
    x, df = a["features"]; p = cfg.patch; n = len(x)
    pt = x.reshape(n, 28 // p, p, 28 // p, p).transpose(0, 1, 3, 2, 4).reshape(n, -1, p * p)
    inten = np.repeat(df.intensity.values[:, None, None], pt.shape[1], 1)
    return {"patches": (np.concatenate([pt, inten], -1).astype("float32"), df.y.values)}

def split(cfg, a, t, spec=None):
    x, y = a["patches"]; idx = np.random.default_rng(cfg.seed).permutation(len(x))
    a1, a2 = int(cfg.split[0] * len(x)), int((cfg.split[0] + cfg.split[1]) * len(x))
    f = lambda i: (x[i], y[i])
    return {"train_set": f(idx[:a1]), "val_set": f(idx[a1:a2]), "test_set": f(idx[a2:])}

def _acc(m, s):
    s = (s[0], s[1].astype("int64"))
    x, y = map(torch.tensor, s)
    with torch.no_grad(): return (m(x).argmax(1) == y).float().mean().item()

def train(cfg, a, t, spec=None):
    torch.manual_seed(cfg.seed)
    x, y = map(torch.tensor, (a["train_set"][0], a["train_set"][1].astype("int64"))); d = x.shape[1] * x.shape[2]
    m = nn.Sequential(nn.Flatten(), nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 10))
    o = torch.optim.Adam(m.parameters(), cfg.lr)
    for e in range(cfg.epochs):
        for i in torch.randperm(len(x)).split(cfg.batch_size):
            o.zero_grad(); nn.functional.cross_entropy(m(x[i]), y[i]).backward(); o.step()
        t.metric("val_acc", _acc(m, a["val_set"]), e)
    return {"model": m}

def test(cfg, a, t, spec=None):
    acc = _acc(a["model"], a["test_set"]); t.metric("test_acc", acc)
    return {"metrics": {"test_acc": acc}}

def output(cfg, a, t, spec=None):
    return {"report": {**a["metrics"], "params": sum(p.numel() for p in a["model"].parameters())}}
