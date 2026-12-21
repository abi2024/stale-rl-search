"""Prints each arm whose best learning rate is the top of the grid (5e-4), i.e. whose optimum is not yet bracketed."""
import glob, json, os
for arm in ["imit", "grpo", "oapl", "ggpo"]:
    best = None
    for d in glob.glob("lrcheck/%s_*" % arm):
        p = os.path.join(d, "result.json")
        if os.path.exists(p):
            r = json.load(open(p))
            k = (r["best_tune"]["em"], -r["config"]["lr"])
            if best is None or k > best[0]:
                best = (k, r["config"]["lr"])
    if best and abs(best[1] - 5e-4) < 1e-12:
        print(arm)
