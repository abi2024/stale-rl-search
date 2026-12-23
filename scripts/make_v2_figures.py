"""Draws report/fig_stability.pdf and report/fig_tradeoff.pdf (CPU only) from
results/main_runs.json (v1), results/v2_main/ and results/v2_ext/."""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN, EXT = os.path.join(ROOT, "results/v2_main"), os.path.join(ROOT, "results/v2_ext")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})


def load(path):
    with open(path) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(ROOT, "report", name + ".pdf"), metadata={"CreationDate": None})
    if os.environ.get("PREVIEW"):
        fig.savefig(os.path.join(os.environ["PREVIEW"], name + ".png"), dpi=220)
    plt.close(fig)


def stability():
    v1 = load(os.path.join(ROOT, "results/main_runs.json"))
    data = {}
    for arm in ("oapl", "ggpo"):
        data["v1", arm] = [(v1["updates"], v1["runs"][f"{arm}_s{s}"]["tune_em"]) for s in range(3)]
        curves = [load(f"{MAIN}/{arm}_v2_s{s}/result.json")["curve"] for s in range(3)]
        data["v2", arm] = [([c["update"] for c in cv], [c["em"] for c in cv]) for cv in curves]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.6), sharex=True, sharey=True)
    for i, ver in enumerate(("v1", "v2")):
        for j, arm in enumerate(("oapl", "ggpo")):
            ax = axes[i][j]
            start = data[ver, arm][0][1][0]
            ax.axhline(start, color=MUTED, lw=0.9, ls=(0, (4, 2.5)), zorder=1)
            for s, (color, mk) in enumerate(zip((BLUE, ORANGE, AQUA), "os^")):
                x, y = data[ver, arm][s]
                assert y[0] == start
                ax.plot(x, y, color=color, marker=mk, lw=1.5, ms=4.2, mec="white", mew=0.6, zorder=3, clip_on=False, label=f"seed {s}")
            ax.set_title(f"{arm.upper()} {ver}", loc="left", fontsize=9, fontweight="bold", pad=4)
            ax.set(ylim=(0, 55), yticks=range(0, 51, 10), xticks=range(0, 241, 60), xlim=(-6, 246))
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
            ax.tick_params(length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
    axes[1][0].text(243, 31.4, "untrained", ha="right", va="top", fontsize=7.5, color=MUTED)
    for ax in axes[1]:
        ax.set_xlabel("Training update")
    fig.supylabel("Tuning-set exact match (%)", fontsize=8, x=0.012)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.995, 1.005), handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.885, bottom=0.115, wspace=0.07, hspace=0.30)
    save(fig, "fig_stability")


def point(folder):
    """Gold-found share and EM among gold-found questions (both %) for one run."""
    with open(os.path.join(folder, "test_per_question.jsonl")) as f:
        r = [json.loads(l) for l in f]
    g = [x for x in r if x["gold_found"]]
    return 100 * len(g) / len(r), 100 * sum(x["em"] for x in g) / len(g)


LABEL = {"base_v2": "Untrained", "tis_v2": "TIS-GRPO", "imit_v2_480": "Imitation", "imit_allpos": "Imitation (all)",
         "ggpo_v2": "GGPO", "oapl_v2": "OAPL", "imit_to_oapl": "Imitation\u2192OAPL"}
STYLE = {"base_v2": (MUTED, "D"), "imit_v2_480": (ORANGE, "s"), "imit_allpos": (ORANGE, "s"), "imit_to_oapl": (AQUA, "^"),
         "tis_v2": (BLUE, "o"), "ggpo_v2": (BLUE, "o"), "oapl_v2": (BLUE, "o")}


def tradeoff():
    hot = {a: (MAIN if a.endswith(("v2", "480")) else EXT) for a in LABEL}
    ood = {a: f"{EXT}/ood_2wiki" for a in ("base_v2", "tis_v2", "imit_v2_480", "ggpo_v2", "oapl_v2")}
    # label offset in points and alignment, chosen so no label touches a marker, bar or other label
    off = [{"base_v2": (6, 0, "left"), "tis_v2": (6, -1, "left"), "imit_v2_480": (-7, -5, "right"), "imit_allpos": (-16, 13, "left"),
            "ggpo_v2": (5, -9, "left"), "oapl_v2": (7, 6, "left"), "imit_to_oapl": (-4, 17, "left")},
           {"base_v2": (7, 0, "left"), "tis_v2": (-10, 0, "right"), "imit_v2_480": (-6, 3, "right"), "ggpo_v2": (6, -9, "left"),
            "oapl_v2": (-3, 9, "right")}]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for ax, arms, o, title in zip(axes, (hot, ood), off, ("HotpotQA test", "2WikiMultiHopQA (zero-shot)")):
        for a, root in arms.items():
            p = [point(f"{root}/{a}")] if a == "base_v2" else [point(f"{root}/{a}_s{s}") for s in range(3)]
            xs, ys = zip(*p)
            mx, my = st.mean(xs), st.mean(ys)
            ex, ey = (st.stdev(xs), st.stdev(ys)) if len(p) > 1 else (0, 0)
            c, mk = STYLE[a]
            ax.errorbar(mx, my, xerr=ex or None, yerr=ey or None, fmt=mk, color=c, ms=6, mec="white", mew=0.7, elinewidth=0.9, capsize=0, zorder=3)
            dx, dy, ha = o[a]
            ax.annotate(LABEL[a], (mx, my), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.5, color=INK, zorder=4)
            print("%-28s %-12s gold %.2f +- %.2f   EM|gold %.2f +- %.2f" % (title, a, mx, ex, my, ey))
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=5)
        ax.set_xlabel("Gold evidence found (%)")
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(xlim=(40, 74), ylim=(41, 62.5), xticks=range(40, 73, 10), yticks=range(45, 61, 5), ylabel="Exact match when evidence found (%)")
    axes[1].set(xlim=(57, 88), ylim=(18, 52), xticks=range(60, 87, 10), yticks=range(20, 51, 10))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.165, wspace=0.14)
    save(fig, "fig_tradeoff")


if __name__ == "__main__":
    stability()
    tradeoff()
