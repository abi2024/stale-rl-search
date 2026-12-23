"""Stage 2 summary. Reads <dir>/<run>/{result.json,test_per_question.jsonl,train_metrics.jsonl}.
Usage: python scripts/summarize_v2.py [results/v2_main]"""
import json, os, statistics as st, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "results/v2_main"
ARMS = ["imit_v2_480", "tis_v2", "oapl_v2", "ggpo_v2"]
PAIRS = [("oapl_v2", "imit_v2_480"), ("ggpo_v2", "imit_v2_480"), ("oapl_v2", "tis_v2"), ("ggpo_v2", "tis_v2"), ("tis_v2", "imit_v2_480")]
REPS = 4000
jl = lambda p: [json.loads(l) for l in open(p)]
def pq(run): return {d["qid"]: d for d in jl(f"{D}/{run}/test_per_question.jsonl")}
base = pq("base_v2"); Q = sorted(base)
runs = {"base_v2": [("base_v2", base)]}
for a in ARMS:
    runs[a] = [(f"{a}_s{s}", pq(f"{a}_s{s}")) for s in range(3) if os.path.exists(f"{D}/{a}_s{s}/test_per_question.jsonl")]
def stats(r):
    assert sorted(r) == Q, "test questions differ"
    g = [q for q in Q if r[q]["gold_found"]]
    return [100 * sum(r[q]["em"] for q in Q) / len(Q), 100 * sum(r[q]["f1"] for q in Q) / len(Q),
            sum(r[q]["n_search"] for q in Q) / len(Q), 100 * len(g) / len(Q), 100 * sum(r[q]["em"] for q in g) / len(g)]
print("1. TEST (1,000 questions)")
print("%-18s %6s %6s %6s %7s %14s" % ("run", "EM", "F1", "srch", "gold%", "P(EM|gold)%"))
for a, rs in runs.items():
    S = [stats(r) for _, r in rs]
    for (n, _), s in zip(rs, S): print("%-18s %6.1f %6.1f %6.2f %7.1f %14.1f" % (n, *s))
    if len(S) > 1:
        print("%-18s %s" % ("  mean ± sample SD", "  ".join("%.2f ± %.2f" % (st.mean(c), st.stdev(c)) for c in zip(*S))))
print("\n2. TUNING EM CURVES (300 questions). 'Dropped' = a trained checkpoint scored below the update-0 score")
for a in ARMS:
    drops = 0
    for n, _ in runs[a]:
        r = json.load(open(f"{D}/{n}/result.json")); c = r["curve"]; low = min(c[1:], key=lambda x: x["em"])
        bad = low["em"] < c[0]["em"]; drops += bad
        print("%-18s %s | best u%d | lowest trained %.1f at u%d%s" % (n, " ".join("%d:%.1f" % (x["update"], x["em"]) for x in c), r["best_tune"]["update"], low["em"], low["update"], "  DROPPED" if bad else ""))
    print("   %s dropped below start: %d/%d" % (a, drops, len(runs[a])))
print("\n3. PAIRED TEST EM DIFFERENCES, 95%% bootstrap, %d reps" % REPS)
rng = np.random.default_rng(0); n = len(Q); qi = rng.integers(0, n, (REPS, n)); lo, hi = int(.025 * REPS), int(.975 * REPS)
M = {a: np.array([[r[q]["em"] for q in Q] for _, r in rs]) for a, rs in runs.items() if rs}
for x, y in PAIRS + [(a, "base_v2") for a in ARMS]:
    if x not in M or y not in M: continue
    d = M[x].mean(0) - M[y].mean(0); qb = np.sort(d[qi].mean(1)); h = np.empty(REPS)
    for i in range(REPS):
        sx, sy = rng.integers(0, len(M[x]), len(M[x])), rng.integers(0, len(M[y]), len(M[y]))
        h[i] = (M[x][sx].mean(0) - M[y][sy].mean(0))[qi[i]].mean()
    h.sort()
    print("%-26s %+6.2f  question-only [%+.2f, %+.2f]  hierarchical [%+.2f, %+.2f]" % (f"{x} - {y}", *(100 * v for v in (d.mean(), qb[lo], qb[hi], h[lo], h[hi]))))
print("\n4. TRAINING METRICS")
print("%-18s %7s %10s %10s %10s %14s %8s" % ("run", "updates", "tok_kl_k2", "seq_kl_pos", "seq_kl_neg", "max grad_norm", "minutes"))
for a in ARMS:
    for name, _ in runs[a]:
        m = jl(f"{D}/{name}/train_metrics.jsonl"); z = m[-1]; g = max(m, key=lambda x: x["grad_norm"])
        print("%-18s %7d %10.4g %10.4g %10.4g %8.4g @u%-4d %7.1f" % (name, z["update"], z["tok_kl_k2"], z["seq_kl_pos"], z["seq_kl_neg"], g["grad_norm"], g["update"], json.load(open(f"{D}/{name}/result.json"))["train_minutes"]))
