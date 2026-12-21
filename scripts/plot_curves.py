"""Draws the tuning-curve figure for the report from results/main_runs.json."""
import json
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("results/main_runs.json"))
x = d["updates"]
INK, MUTED, LINE = "#191919", "#666666", "#257de0"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.6, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
names = {"imit": "Imitation", "grpo": "GRPO", "oapl": "OAPL", "ggpo": "GGPO"}
fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.95), sharey=True)
for ax, arm in zip(axes, names):
    ax.axhline(d["runs"]["imit_s0"]["tune_em"][0], color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for s in range(3):
        y = d["runs"][f"{arm}_s{s}"]["tune_em"]
        ax.plot(x, y, color=LINE, lw=1.5, marker="o", ms=3.2, mec="white", mew=0.6, zorder=3, clip_on=False)
    test = [d["runs"][f"{arm}_s{s}"]["test"]["em"] for s in range(3)]
    ax.set_title(f"{names[arm]}", fontsize=8.5, color=INK, loc="left", pad=4)
    ax.set_xticks(x)
    ax.set_ylim(0, 55)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
    ax.tick_params(length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Update")
axes[0].set_ylabel("Tuning-set exact match")
axes[0].annotate("untrained", xy=(240, 34.7), xytext=(240, 27.5), ha="right", fontsize=7, color=MUTED)
fig.tight_layout(pad=0.4, w_pad=0.8)
fig.savefig("report/curves.pdf")
fig.savefig("/tmp/curves.png", dpi=170)
for arm in names:
    t = [d["runs"][f"{arm}_s{s}"]["test"] for s in range(3)]
    e = [v["em"] for v in t]
    print(arm, "EM %.1f +- %.1f" % (st.mean(e), st.stdev(e)), "F1 %.1f" % st.mean(v["f1"] for v in t), "srch %.2f" % st.mean(v["searches_per_q"] for v in t),
          "zero %.1f" % st.mean(v["zero_search_share"] for v in t), "gold %.1f" % st.mean(v["gold_found_share"] for v in t))
