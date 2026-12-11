import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import datasets


def raw(cfg, a, t, spec=None):
    tr = datasets.CIFAR100(cfg.data_dir, train=True, download=True)
    te = datasets.CIFAR100(cfg.data_dir, train=False, download=True)
    n_tr = getattr(cfg, "subset", len(tr.data))
    n_te = max(1, min(len(te.data), n_tr // 5))
    return {
        "raw_train": (tr.data[:n_tr], np.array(tr.targets[:n_tr])),
        "raw_test": (te.data[:n_te], np.array(te.targets[:n_te])),
    }


def validate_clean(cfg, a, t, spec=None):
    def _clean(pair):
        x, y = pair
        keep = x.reshape(len(x), -1).std(1) > 1e-4
        return x[keep].astype("float32") / 255.0, y[keep]

    return {
        "clean_train": _clean(a["raw_train"]),
        "clean_test": _clean(a["raw_test"]),
    }


def image_stats(cfg, a, t, spec=None):
    x, y = a["clean_train"]
    rgb = x.mean(axis=(1, 2))
    meta = pd.DataFrame({
        "id": np.arange(len(x)),
        "y": y,
        "r_mean": rgb[:, 0],
        "g_mean": rgb[:, 1],
        "b_mean": rgb[:, 2],
        "contrast": x.reshape(len(x), -1).std(1),
    })
    return {"train_meta": meta}


def normalize(cfg, a, t, spec=None):
    x_tr, y_tr = a["clean_train"]
    x_te, y_te = a["clean_test"]
    mean = x_tr.mean(axis=(0, 1, 2), keepdims=True)
    std = x_tr.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    # Convert from NHWC to NCHW for Conv2d
    tr_nchw = ((x_tr - mean) / std).transpose(0, 3, 1, 2).astype("float32")
    te_nchw = ((x_te - mean) / std).transpose(0, 3, 1, 2).astype("float32")
    return {
        "norm_train": (tr_nchw, y_tr),
        "norm_test": (te_nchw, y_te),
        "norm_stats": {"mean": mean.squeeze().tolist(), "std": std.squeeze().tolist()},
    }


def augment(cfg, a, t, spec=None):
    rng = np.random.default_rng(cfg.seed)
    x, y = a["norm_train"]
    flip = rng.random(len(x)) < 0.5
    x_aug = x.copy()
    x_aug[flip] = x_aug[flip, :, :, ::-1]
    noise = rng.normal(0.0, 0.05, size=x_aug.shape).astype("float32")
    return {"aug_train": (np.concatenate([x, x_aug + noise], axis=0), np.concatenate([y, y], axis=0))}


def join_features(cfg, a, t, spec=None):
    x, y = a["aug_train"]
    meta = a["train_meta"]
    dup_meta = pd.concat([meta, meta], ignore_index=True)
    dup_meta["aug_id"] = np.arange(len(dup_meta))
    return {"joined_train": (x, dup_meta)}


def split(cfg, a, t, spec=None):
    x, df = a["joined_train"]
    y = df["y"].values
    idx = np.random.default_rng(cfg.seed).permutation(len(x))
    val_frac = float(getattr(cfg, "val_split", 0.15))
    cut = int((1.0 - val_frac) * len(x))
    return {
        "train_set": (x[idx[:cut]], y[idx[:cut]]),
        "val_set": (x[idx[cut:]], y[idx[cut:]]),
    }


def _build_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 256),
        nn.ReLU(),
        nn.Linear(256, 100),
    )


def _eval_split(m, s):
    x = torch.tensor(s[0], dtype=torch.float32)
    y = torch.tensor(s[1], dtype=torch.long)
    with torch.no_grad():
        logits = m(x)
        loss = nn.functional.cross_entropy(logits, y).item()
        preds = logits.argmax(1)
        acc = (preds == y).float().mean().item()
    return acc, loss, preds.numpy(), y.numpy()


def train(cfg, a, t, spec=None):
    torch.manual_seed(cfg.seed)
    x = torch.tensor(a["train_set"][0], dtype=torch.float32)
    y = torch.tensor(a["train_set"][1], dtype=torch.long)
    m = _build_cnn()
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr)
    for e in range(cfg.epochs):
        m.train()
        for i in torch.randperm(len(x)).split(cfg.batch_size):
            opt.zero_grad()
            nn.functional.cross_entropy(m(x[i]), y[i]).backward()
            opt.step()
        m.eval()
        val_acc, val_loss, _, _ = _eval_split(m, a["val_set"])
        t.metric("val_acc", val_acc, e)
        t.metric("val_loss", val_loss, e)
    return {"model": m}


def calibrate_threshold(cfg, a, t, spec=None):
    m = a["model"]
    m.eval()
    x = torch.tensor(a["val_set"][0], dtype=torch.float32)
    y = torch.tensor(a["val_set"][1], dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(m(x), dim=1)
        conf, preds = probs.max(1)
        mask = conf >= 0.2
        sel_acc = (preds[mask] == y[mask]).float().mean().item() if mask.any() else 0.0
    t.metric("val_selective_acc", sel_acc)
    return {"calibration": {"conf_threshold": 0.2, "val_selective_acc": sel_acc}}


def test(cfg, a, t, spec=None):
    m = a["model"]
    m.eval()
    test_acc, test_loss, preds, targets = _eval_split(m, a["norm_test"])
    t.metric("test_acc", test_acc)
    t.metric("test_loss", test_loss)
    return {
        "metrics": {"test_acc": test_acc, "test_loss": test_loss},
        "predictions": (preds, targets),
    }


def error_analysis(cfg, a, t, spec=None):
    preds, targets = a["predictions"]
    per_class = []
    for c in range(100):
        idx = targets == c
        if idx.any():
            per_class.append((c, float((preds[idx] == c).mean())))
    per_class.sort(key=lambda item: item[1])
    worst_5 = [{"class_id": c, "acc": acc} for c, acc in per_class[:5]]
    return {"error_summary": {"worst_classes": worst_5, "evaluated_classes": len(per_class)}}


def output(cfg, a, t, spec=None):
    return {
        "report": {
            **a["metrics"],
            **a["calibration"],
            **a["error_summary"],
            "norm_stats": a["norm_stats"],
            "params": sum(p.numel() for p in a["model"].parameters()),
        }
    }