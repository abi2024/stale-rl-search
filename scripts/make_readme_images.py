"""Draws the three README images. Chart values come from results/v2_main and results/v2_ext.

Usage: python scripts/make_readme_images.py [output folder, default docs/images]
Units: 1000 wide = 10 inches. y grows downward.
"""
import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.environ.get("REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs/images")
INK, MUTED, LINE, SOFT = "#1b1f24", "#59636e", "#c9d1d9", "#f6f8fa"
BLUE, ORANGE, GREEN, RED = "#1f6feb", "#d4590e", "#12805c", "#b3261e"
TINT = {BLUE: "#eaf2ff", ORANGE: "#fff1e8", GREEN: "#e6f6f0", MUTED: SOFT, INK: "#ffffff"}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "text.color": INK})
BIG, MID, SMALL = 17, 12.5, 11


def canvas(h):
    fig = plt.figure(figsize=(10, h / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1000), ylim=(h, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=MID, color=INK, weight="normal", ha="center", va="center", **k):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=1.3, zorder=5, **k)


def box(ax, x, y, w, h, title="", sub="", color=INK, fill=None, lw=1.4, size=MID):
    """Rounded box with a bold first line and an optional plain second part. x, y = top left."""
    ax.add_patch(FancyBboxPatch((x + 8, y + 8), w - 16, h - 16, boxstyle="round,pad=8,rounding_size=10",
                                fc=fill or TINT.get(color, "white"), ec=color if color != INK else "#8c959f", lw=lw, zorder=2))
    n = sub.count("\n") + 1 if sub else 0
    t = title.count("\n") + 1 if title else 0
    line, gap = 20.5, 4 if sub else 0
    top = y + h / 2 - ((n + t) * line + gap) / 2
    if title:
        text(ax, x + w / 2, top + t * line / 2, title, size, color if color not in (INK, MUTED) else INK, "bold")
    if sub:
        text(ax, x + w / 2, top + t * line + n * line / 2 + gap, sub, SMALL, INK if color != MUTED else MUTED)


def arrow(ax, a, b, color=MUTED, curve=0.0, lw=1.8, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color, lw=lw, ls=ls, zorder=3,
                                 connectionstyle=f"arc3,rad={curve}", shrinkA=0, shrinkB=0))


def path(ax, pts, color=MUTED, lw=1.8):
    """Right-angled line that ends in an arrow head."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, zorder=3, solid_joinstyle="round", solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color, lw=lw)


def mark(ax, x, y, right, r=11):
    c = GREEN if right else RED
    ax.scatter([x], [y], s=(2 * r * 0.72) ** 2, color=c, zorder=4, lw=0)
    ax.text(x, y + 0.5, "\u2713" if right else "\u2717", fontsize=11.5, color="white", ha="center", va="center",
            family="DejaVu Sans", fontweight="bold", zorder=6)


def premise():
    fig, ax = canvas(430)
    text(ax, 30, 36, "Can a search agent keep learning from its own old attempts?", BIG, weight="bold", ha="left")
    for x, c in ((25, MUTED), (510, BLUE)):
        ax.add_patch(FancyBboxPatch((x + 10, 78), 445, 238, boxstyle="round,pad=10,rounding_size=14", fc="white", ec=LINE, lw=1.2, zorder=1))
    # usual loop
    text(ax, 45, 94, "Usual RL", 13.5, weight="bold", ha="left")
    text(ax, 45, 118, "New attempts for every update. Slow and costly.", SMALL, MUTED, ha="left")
    box(ax, 45, 150, 125, 78, "Write", "new attempts", MUTED)
    box(ax, 200, 150, 115, 78, "Learn", "one update", MUTED)
    box(ax, 345, 150, 125, 78, "Discard", "the attempts", MUTED)
    arrow(ax, (172, 189), (197, 189))
    arrow(ax, (317, 189), (342, 189))
    path(ax, [(407, 230), (407, 274), (107, 274), (107, 232)])
    text(ax, 257, 292, "repeat with the updated model", SMALL, MUTED)
    # frozen data
    text(ax, 530, 94, "This project", 13.5, BLUE, "bold", ha="left")
    text(ax, 530, 118, "Write once, freeze, then only reuse.", SMALL, MUTED, ha="left")
    box(ax, 528, 150, 118, 78, "Write once", "before training", MUTED)
    box(ax, 676, 150, 136, 78, "48,000", "frozen attempts", BLUE, lw=2.2)
    box(ax, 842, 150, 120, 78, "Learn", "240+ updates", INK)
    arrow(ax, (648, 189), (673, 189))
    arrow(ax, (814, 189), (839, 189), BLUE)
    path(ax, [(902, 230), (902, 274), (744, 274), (744, 232)], BLUE)
    text(ax, 822, 292, "same attempts again", SMALL, BLUE)
    # questions
    text(ax, 30, 366, "Question 1", MID, weight="bold", ha="left")
    text(ax, 138, 366, "Does the choice of loss matter?", MID, ha="left")
    text(ax, 30, 398, "Question 2", MID, weight="bold", ha="left")
    text(ax, 138, 398, "Does any RL loss beat simply imitating the attempts that were right?", MID, ha="left")
    return fig


def section(ax, y, n, title, note=""):
    ax.scatter([44], [y], s=430, color=INK, zorder=4, lw=0)
    text(ax, 44, y + 0.5, str(n), MID, "white", "bold")
    t = text(ax, 68, y, title, 14, weight="bold", ha="left")
    if note:
        ax.annotate(note, xy=(1, 0.5), xycoords=t, xytext=(9, 0), textcoords="offset points", va="center", fontsize=SMALL, color=MUTED)


def loop():
    fig, ax = canvas(890)
    text(ax, 30, 36, "The experiment: same frozen attempts, only the loss is swapped", BIG, weight="bold", ha="left")
    # 1 one attempt
    section(ax, 86, 1, "The agent tries a question")
    box(ax, 30, 114, 200, 92, "Question", "needs facts from\ntwo or more pages", MUTED)
    box(ax, 280, 114, 150, 92, "Agent", "Qwen3-4B\n+ LoRA adapter", BLUE)
    box(ax, 530, 114, 170, 92, "BM25 search", "40,257 paragraphs\nreturns the top 3", MUTED)
    box(ax, 780, 114, 190, 92, "Short answer", "right = 1, wrong = 0\nno other reward", MUTED)
    arrow(ax, (232, 160), (277, 160))
    arrow(ax, (432, 146), (527, 146))
    arrow(ax, (527, 176), (432, 176))
    text(ax, 480, 131, "query", SMALL, MUTED)
    text(ax, 480, 192, "passages", SMALL, MUTED)
    path(ax, [(355, 208), (355, 232), (875, 232), (875, 208)])
    text(ax, 615, 247, "after at most 4 searches", SMALL, MUTED)
    # 2 frozen data, to scale
    section(ax, 290, 2, "Freeze the data", "3,000 questions \u00d7 16 attempts each, written once by the untrained model")
    x0, w = 30, 940
    for name, n, c, fc in (("Never right", 1669, MUTED, "#dfe3e8"), ("Both right and wrong: used for training", 672, BLUE, BLUE), ("Always right", 659, MUTED, "#dfe3e8")):
        ww = w * n / 3000
        ax.add_patch(Rectangle((x0, 318), ww - 3, 48, fc=fc, ec="none", zorder=2))
        text(ax, x0 + ww / 2, 342, f"{n:,}", 13.5, "white" if c == BLUE else INK, "bold")
        text(ax, x0 + ww / 2, 382, name, SMALL, c if c == BLUE else MUTED, "bold" if c == BLUE else "normal")
        x0 += ww
    # 3 training loop
    section(ax, 436, 3, "Train", "240 to 480 updates, always on the same frozen attempts")
    box(ax, 30, 474, 170, 148, "", "", BLUE)
    text(ax, 115, 499, "8 attempts at", SMALL)
    text(ax, 115, 518, "one of the 672", SMALL)
    for i, ok in enumerate((1, 0, 0, 1, 0, 1, 0, 0)):
        mark(ax, 72 + (i % 4) * 29, 555 + (i // 4) * 32, ok)
    cards = [("Imitation", "copy the right ones,\nignore the wrong ones", ORANGE), ("TIS-GRPO", "push right up, wrong down,\nwith capped weights", BLUE),
             ("OAPL", "move each attempt to a\ntarget set by its reward", BLUE), ("GGPO", "push until the rewards,\nminus drift, level out", BLUE)]
    ax.add_patch(FancyBboxPatch((258, 462), 472, 174, boxstyle="round,pad=8,rounding_size=12", fc="white", ec="#8c959f", lw=1.4, ls=(0, (4, 3)), zorder=1))
    for i, (t, s, c) in enumerate(cards):
        box(ax, 262 + (i % 2) * 234, 465 + (i // 2) * 86, 230, 82, t, s, c)
    text(ax, 494, 661, "swap in one loss", MID, weight="bold")
    box(ax, 800, 504, 170, 88, "Update", "the LoRA adapter", INK)
    arrow(ax, (202, 548), (247, 548))
    arrow(ax, (741, 548), (797, 548))
    path(ax, [(885, 594), (885, 690), (115, 690), (115, 626)])
    text(ax, 494, 707, "next update: new groups, same frozen attempts", SMALL, MUTED)
    # 4 test
    section(ax, 762, 4, "Test", "3 seeds per loss")
    box(ax, 30, 790, 270, 74, "Pick the best checkpoint", "on 300 tuning questions", MUTED)
    box(ax, 370, 790, 280, 74, "HotpotQA", "1,000 held-out questions", INK)
    box(ax, 690, 790, 280, 74, "2WikiMultiHopQA", "1,000 questions, no training on it", INK)
    path(ax, [(302, 827), (367, 827)])
    text(ax, 670, 827, "+", 15, MUTED, "bold")
    return fig


def em(folder):
    with open(os.path.join(ROOT, "results", folder, "test_per_question.jsonl")) as f:
        r = [json.loads(l)["em"] for l in f]
    assert len(r) == 1000, folder
    return 100 * sum(r) / len(r)


ROWS = [("Untrained", "base_v2", MUTED, "D"), ("TIS-GRPO", "tis_v2", BLUE, "o"), ("GGPO", "ggpo_v2", BLUE, "o"), ("OAPL", "oapl_v2", BLUE, "o"),
        ("Imitation", "imit_v2_480", ORANGE, "s"), ("Imitation, then OAPL", "imit_to_oapl", GREEN, "^")]


def results():
    fig, ax = canvas(520)
    text(ax, 30, 36, "The loss matters, but imitation is hard to beat", BIG, weight="bold", ha="left")
    panels = [(250, 330, "HotpotQA", "the training dataset", lambda a: "v2_ext" if a == "imit_to_oapl" else "v2_main"),
              (640, 330, "2WikiMultiHopQA", "never trained on", lambda a: None if a == "imit_to_oapl" else "v2_ext/ood_2wiki")]
    y0, dy = 152, 48
    for x0, w, name, note, root in panels:
        text(ax, x0, 82, name, 14, weight="bold", ha="left")
        text(ax, x0, 105, note, SMALL, MUTED, ha="left")
        sx = lambda v: x0 + w * v / 60
        for t in range(0, 61, 20):
            ax.plot([sx(t)] * 2, [128, 418], color="#e4e8ec", lw=1, zorder=0)
            text(ax, sx(t), 434, str(t), SMALL, MUTED)
        for i, (label, arm, c, mk) in enumerate(ROWS):
            y = y0 + i * dy
            if root(arm) is None:
                text(ax, sx(0) + 8, y, "not tested", SMALL, MUTED, ha="left", style="italic")
                continue
            v = [em(f"{root(arm)}/{arm}")] if arm == "base_v2" else [em(f"{root(arm)}/{arm}_s{s}") for s in range(3)]
            m, sd = st.mean(v), st.stdev(v) if len(v) > 1 else 0
            ax.plot([sx(0), sx(m)], [y, y], color=c, lw=9, alpha=0.18, solid_capstyle="butt", zorder=1)
            ax.plot([sx(m - sd), sx(m + sd)], [y, y], color=c, lw=2.2, zorder=3)
            ax.scatter([sx(m)], [y], s=95, marker=mk, color=c, edgecolor="white", lw=1, zorder=4)
            text(ax, sx(m + sd) + 12, y, f"{m:.1f}", MID, c if c != MUTED else INK, "bold", ha="left")
            print(f"{name:16s} {label:22s} {m:.2f} +- {sd:.2f}  seeds {[round(z, 1) for z in v]}")
    for i, (label, arm, c, mk) in enumerate(ROWS):
        text(ax, 232, y0 + i * dy, label, MID, c if c != MUTED else INK, "bold", ha="right")
    text(ax, 610, 458, "Questions answered exactly right (%)", MID)
    text(ax, 30, 494, "Mean of 3 seeds on 1,000 questions; line = \u00b11 standard deviation. Untrained is one run.", SMALL, MUTED, ha="left")
    return fig


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, f in (("1_premise", premise), ("2_experiment_loop", loop), ("3_results", results)):
        fig = f()
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, facecolor="white")
        plt.close(fig)
