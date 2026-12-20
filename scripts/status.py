"""Prints a compact status of every stage and every finished run (for copying into the analysis sheet)."""
import glob
import json
import os

for s in sorted(glob.glob("logs/*.status")):
    name = os.path.basename(s)[:-7]
    last = ""
    try:
        lines = [l for l in open(f"logs/{name}.log", errors="replace").read().splitlines() if l.strip()]
        last = lines[-1][-200:] if lines else ""
    except OSError:
        pass
    print(f"[{name}] {open(s).read().strip()} | {last}")
for d in sorted(glob.glob("lrcheck/*") + glob.glob("runs/*")):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    out = {"run": d}
    if "curve" in r:
        out["tune_em"] = [[c["update"], round(c["em"], 1)] for c in r["curve"]]
        out["tune_srch"] = [round(c["searches_per_q"], 2) for c in r["curve"]]
        out["best"] = r["best_tune"].get("update")
        out["groups"] = r["n_groups"]
        out["min"] = round(r["train_minutes"])
    if "test" in r:
        out["test"] = {k: round(v, 2) for k, v in r["test"].items()}
    print(json.dumps(out))
