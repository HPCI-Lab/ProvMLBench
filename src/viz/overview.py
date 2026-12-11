from .common import colors, save, plt

def run(df, P, out):
    pc = [p for p in P if p.startswith("p_")]
    g = df.groupby(P).agg(n=("tracker", "nunique")).reset_index().sort_values("n", ascending=False)   # config covering most trackers
    b = (
        df.merge(g.iloc[[0]][P], on=P)
        .assign(_is_none=lambda d: d["tracker"] != "none")
        .sort_values(["_is_none", "tracker"])
        .drop(columns="_is_none")
    )
    col = colors(df); x = list(range(len(b)))
    def fig(name, title, draw):
        f, a = plt.subplots(figsize=(8, 4.5)); draw(a)
        a.set_xticks(x); a.set_xticklabels(b.tracker, rotation=60, ha="right"); a.grid(alpha=.3, axis="y"); a.set_title(title, fontsize=10)
        save(f, out / f"overview_{name}.pdf")
    def cold(a):
        bot = 0
        for m, l in [("import_s", "import"), ("start_s", "init"), ("end_s", "finalize")]:
            a.bar(x, b[m], bottom=bot, label=l); bot = bot + b[m]
        a.set_ylabel("s"); a.legend()
    fig("coldstart", "Cold-start / finalise cost", cold)
    for name, m, t, yl in [("overhead", "d_wall_s", "Wall-time overhead vs none", "s"), ("step_latency", "step_median_ms", "Median step latency", "ms"), ("loc", "loc", "Adapter LOC", "lines")]:
        fig(name, t, lambda a, m=m, yl=yl: (a.bar(x, b[m], color=[col[k] for k in b.tracker]), a.set_ylabel(yl)))