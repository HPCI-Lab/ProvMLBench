"""usage: python fidelity_table.py [--root .] [--out results/fidelity_table.csv]"""
import argparse, glob, json, os
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--out", default="results/fidelity_table.csv")
a = ap.parse_args()
LEV = ["readback", "store", "attr_value", "attr_type", "abort", "crash", "multiproc"]
rows = []
for f in sorted(glob.glob(f"{a.root}/results_fidelity/*.json")):
    r = json.load(open(f)); d = {"tracker": r["tracker"]}
    for k in LEV:
        v = r["levels"].get(k, {}); s = v.get("status")
        d[k] = round(v["value"], 3) if s == "ok" and v.get("value") is not None else {"not_supported": "n/s", "not_evaluated": "n/e"}.get(s, "err")
    d["fidelity_score"] = round(r["fidelity_score"], 3) if r.get("fidelity_score") is not None else None
    d["levels_scored"] = f'{r["levels_scored"]}/{r["levels_total"]}'
    rows.append(d)
df = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
df.to_csv(a.out, index=False); print(df.to_string(index=False)); print("wrote", a.out)