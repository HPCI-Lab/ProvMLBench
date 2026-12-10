"""Compliance-only mode: scan outputs for W3C PROV / RO-Crate / OpenLineage and fill the detected-vs-declared table.
python check_compliance.py tools=[mlflow,yprov4ml] paths=[prov] from_results=false manual.dlprov.w3c_prov=true"""
import csv, glob, json, hydra
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from src import compliance, trackers, mlflow2prov

STD = {"w3c_prov": "W3C PROV", "ro_crate": "RO-Crate", "openlineage": "OpenLineage"}
CAPS = {**trackers.CAPS, "mlflow+mlflow2prov": dict(w3c_prov=True, ro_crate=False, openlineage=False)}
LAB = {2: "yes", 1: "partial", 0: "no"}
sc = lambda v: {"true": 2, "partial": 1}.get(str(v).lower(), 0)

def tool_paths(name, root):
    c = OmegaConf.load(root / "conf/tracker" / f"{name}.yaml"); out = []
    for k in ("dir", "provenance_save_dir", "repo", "zenml_dir"):
        if k in c: out.append(str(c[k]))
    if "uri" in c: out.append(str(c.uri).removeprefix("file:"))
    return [Path(x) if Path(x).is_absolute() else root / x for x in out]

@hydra.main(config_path="conf", config_name="compliance", version_base=None)
def main(cfg: DictConfig):
    root, rows = Path(hydra.utils.get_original_cwd()), {}
    def put(tool, std, v, src, f):
        r = rows.setdefault(tool, {})
        if std not in r or sc(v) > sc(r[std][0]): r[std] = (v, src, f)   # keep the strongest detection
    targets = {t: tool_paths(t, root) for t in cfg.tools}
    if cfg.paths: targets["paths"] = [root / p for p in cfg.paths]
    for t, ps in targets.items():
        res, n = compliance.scan(ps, cfg.limit)
        for k, v in res.items(): put(t, k, v["value"], f"scan({n} files)", v["file"])
    m = cfg.mlflow2prov
    if m.enabled:   # run MLflow2PROV on the mlflow store, report it as its own row
        mc = OmegaConf.load(root / "conf/tracker/mlflow.yaml"); d = OmegaConf.to_container(mc.mlflow2prov, resolve=True)
        d.update({k: v for k, v in m.items() if v is not None and k != "enabled"})
        out = root / d["out"]; ok = mlflow2prov.run(d["cmd"], root / d["repo"], str(mc.uri), out)
        res, n = compliance.scan([out.parent], cfg.limit)
        for k, v in res.items(): put("mlflow+mlflow2prov", k, v["value"], f"mlflow2prov({n} files)" if ok else "mlflow2prov FAILED", v["file"])
    if cfg.from_results:
        fs = glob.glob(str(root / "results_done/*.json")) or glob.glob(str(root / "multirun/**/results.json"), recursive=True) + glob.glob(str(root / "outputs/**/results.json"), recursive=True)
        for f in fs:
            d = json.load(open(f))
            for k in STD:
                if k in d: put(d["tracker"], k, d[k], "runs", f)
    for t, m in cfg.manual.items():
        for k, v in m.items(): rows.setdefault(t, {})[k] = (v, "manual", None)   # manual always wins
    tools = [t for t in dict.fromkeys([*CAPS, *rows]) if t != "none"]
    md = ["| tool | " + " | ".join(STD.values()) + " | source |", "|---|" + "---|" * (len(STD) + 1)]
    flat, js = [], {}
    for t in tools:
        r, cap = rows.get(t, {}), CAPS.get(t, {})
        cells = [f"{LAB[sc(r[k][0])] if k in r else 'n/a'} ({LAB[sc(cap.get(k))] if k in cap else '?'})" for k in STD]
        srcs = sorted({v[1].split("(")[0] for v in r.values()}) or ["-"]
        md.append(f"| {t} | " + " | ".join(cells) + f" | {','.join(srcs)} |")
        flat.append({"tool": t, **{k + "_detected": (str(r[k][0]) if k in r else "n/a") for k in STD},
                     **{k + "_declared": str(cap.get(k, "?")) for k in STD}, "source": ",".join(srcs)})
        js[t] = {k: {"detected": r[k][0], "source": r[k][1], "evidence": r[k][2]} for k in r}
    txt = "detected (declared)\n\n" + "\n".join(md)
    print(txt)
    (root / f"{cfg.out}.md").write_text(txt + "\n"); (root / f"{cfg.out}.json").write_text(json.dumps(js, indent=1, default=str))
    with open(root / f"{cfg.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, flat[0].keys()); w.writeheader(); w.writerows(flat)

if __name__ == "__main__":
    main()
