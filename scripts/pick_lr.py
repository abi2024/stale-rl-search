"""Prints one learning rate per arm (order: imit grpo oapl ggpo) from the learning-rate check.

Rule, fixed before any result was seen: the rate with the higher best tuning-set exact match;
on a tie, the lower rate.
"""
import glob
import json
import os

picks = []
for arm in ["imit", "grpo", "oapl", "ggpo"]:
    best = None
    for d in glob.glob(f"lrcheck/{arm}_*"):
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        key = (r["best_tune"]["em"], -r["config"]["lr"])
        if best is None or key > best[0]:
            best = (key, r["config"]["lr"])
    if best is None:
        raise SystemExit(f"no learning-rate result for {arm}")
    picks.append(f"{best[1]:g}")
print(" ".join(picks))
