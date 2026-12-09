import numpy as np
from matplotlib.colors import ListedColormap
from .common import save, plt

def val(v):
    return 2 if str(v).lower() == "true" else 1 if str(v).lower() == "partial" else 0

def run(df, P, out):
    d = df.sort_values("tracker").drop_duplicates("tracker").set_index("tracker")
    cols = [c for c in ["w3c_prov", "ro_crate", "openlineage", "w3c_prov_declared", "ro_crate_declared", "openlineage_declared", "streams_online"] if c in d]
    M = np.array([[val(d.loc[t, c]) for c in cols] for t in d.index])
    fig, a = plt.subplots(figsize=(1.2 * len(cols) + 3, .5 * len(d) + 2))
    a.imshow(M, cmap=ListedColormap(["#e5e5e5", "#f2c14e", "#5fad56"]), vmin=0, vmax=2, aspect="auto")
    a.set_xticks(range(len(cols))); a.set_xticklabels(cols, rotation=40, ha="right"); a.set_yticks(range(len(d))); a.set_yticklabels(d.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): a.text(j, i, ["no", "partial", "yes"][M[i, j]], ha="center", va="center", fontsize=8)
    if "w3c_prov_declared" in cols: a.axvline(2.5, color="k", lw=2)
    a.set_title("Standards compliance: measured (left) vs declared (right)"); save(fig, out / "compliance.png")
