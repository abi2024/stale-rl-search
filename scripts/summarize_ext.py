"""Tables A (v2 main), B (2Wiki, out of distribution) and C (extensions on HotpotQA).
Usage: python scripts/summarize_ext.py A|B|C ...   (A needs data/test.jsonl for the gold answers)"""
import json, os, statistics as st, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.textnorm import normalize_answer as norm
MAIN = os.environ.get("MAIN", "results/v2_main"); EXT = os.environ.get("EXT", "results/v2_ext"); REPS = 4000
jl = lambda p: [json.loads(l) for l in open(p)]
pq = lambda d: {x["qid"]: x for x in jl(f"{d}/test_per_question.jsonl")}
def seeds(root, a): return [(f"{a}_s{s}", pq(f"{root}/{a}_s{s}")) for s in range(3) if os.path.exists(f"{root}/{a}_s{s}/test_per_question.jsonl")]
def stats(r, Q):
    assert sorted(r) == Q, "question sets differ"
    g = [q for q in Q if r[q]["gold_found"]]; m = lambda k, qs: sum(r[q][k] for q in qs) / len(qs)
    return [100 * m("em", Q), 100 * m("f1", Q), m("n_search", Q), 100 * len(g) / len(Q), 100 * m("em", g)]
def table(runs, Q):
    print("%-18s %6s %6s %6s %7s %12s" % ("run", "EM", "F1", "srch", "gold%", "EM|gold%"))
    for a, rs in runs.items():
        S = [stats(r, Q) for _, r in rs]
        for (n, _), s in zip(rs, S): print("%-18s %6.1f %6.1f %6.2f %7.1f %12.1f" % (n, *s))
        if len(S) > 1: print("  %-16s %s" % ("mean ± SD", "  ".join("%.2f ± %.2f" % (st.mean(c), st.stdev(c)) for c in zip(*S))))
def pairs(runs, Q, P):
    rng = np.random.default_rng(0); n = len(Q); qi = rng.integers(0, n, (REPS, n)); lo, hi = int(.025 * REPS), int(.975 * REPS)
    M = {a: np.array([[r[q]["em"] for q in Q] for _, r in rs]) for a, rs in runs.items() if rs}
    print("paired EM differences, 95%% bootstrap, %d reps" % REPS)
    for x, y in P:
        if x not in M or y not in M: print("%s - %s: missing" % (x, y)); continue
        d = M[x].mean(0) - M[y].mean(0); qb = np.sort(d[qi].mean(1)); h = np.empty(REPS)
        for i in range(REPS):
            sx, sy = rng.integers(0, len(M[x]), len(M[x])), rng.integers(0, len(M[y]), len(M[y]))
            h[i] = (M[x][sx].mean(0) - M[y][sy].mean(0))[qi[i]].mean()
        h.sort()
        print("%-28s %+6.2f  question-only [%+.2f, %+.2f]  hierarchical [%+.2f, %+.2f]" % (f"{x} - {y}", *(100 * v for v in (d.mean(), qb[lo], qb[hi], h[lo], h[hi]))))
def audit(runs, base, Q, gold):
    print("broken-question audit against base_v2. Broke = empty / hit 4 searches / gold inside a longer answer / answer shorter, inside gold / other")
    print("%-18s %7s %10s %6s %6s %6s  %s" % ("run", "Substr%", "Mean_Words", "Cap4%", "Fixed", "Broke", "Broke breakdown"))
    for a, rs in runs.items():
        acc = []
        for n, r in rs:
            A = {q: r[q]["answer"] or "" for q in Q}
            sub = 100 * sum(bool(norm(gold[q])) and norm(gold[q]) in norm(A[q]) for q in Q) / len(Q)
            fixed = [q for q in Q if base[q]["em"] == 0 and r[q]["em"] == 1]; broke = [q for q in Q if base[q]["em"] == 1 and r[q]["em"] == 0]
            c = [0] * 5
            for q in broke:
                x, g = norm(A[q]), norm(gold[q])
                c[0 if not x else 1 if r[q]["n_search"] >= 4 else 2 if g in x else 3 if x in g else 4] += 1
            row = [sub, st.mean(len(A[q].split()) for q in Q), 100 * sum(r[q]["n_search"] >= 4 for q in Q) / len(Q), len(fixed), len(broke)]
            acc.append(row); print("%-18s %7.1f %10.2f %6.1f %6d %6d  %s" % (n, *row, " / ".join(map(str, c))))
        if len(acc) > 1: print("  %-16s %s" % ("mean ± SD", "  ".join("%.2f ± %.2f" % (st.mean(c), st.stdev(c)) for c in zip(*acc))))
def curves(root, runs):
    for a, rs in runs.items():
        for n, _ in rs:
            r = json.load(open(f"{root}/{n}/result.json")); c = r["curve"]; low = min(c[1:], key=lambda x: x["em"])
            print("%-18s %s | best u%d | lowest trained %.1f at u%d%s | groups %d | %.1f min" % (n, " ".join("%d:%.1f" % (x["update"], x["em"]) for x in c), r["best_tune"]["update"], low["em"], low["update"], "  BELOW START" if low["em"] < c[0]["em"] else "", r["n_groups"], r["train_minutes"]))
ARMS = ["imit_v2_480", "tis_v2", "oapl_v2", "ggpo_v2"]
for T in sys.argv[1:]:
    if T == "A":
        print("TABLE A. v2 main, HotpotQA test (1,000)"); base = pq(f"{MAIN}/base_v2"); Q = sorted(base)
        R = {"base_v2": [("base_v2", base)], **{a: seeds(MAIN, a) for a in ARMS}}; table(R, Q); print()
        pairs(R, Q, [("oapl_v2", "imit_v2_480"), ("ggpo_v2", "imit_v2_480"), ("oapl_v2", "tis_v2"), ("ggpo_v2", "tis_v2"), ("imit_v2_480", "tis_v2"), ("oapl_v2", "ggpo_v2")]); print()
        audit(R, base, Q, {d["qid"]: d["answer"] for d in jl("data/test.jsonl")})
    if T == "B":
        O = f"{EXT}/ood_2wiki"; print("TABLE B. Zero-shot 2WikiMultihopQA (1,000)"); base = pq(f"{O}/base_v2"); Q = sorted(base)
        R = {"base_v2": [("base_v2", base)], **{a: seeds(O, a) for a in ARMS}}; table(R, Q); print()
        pairs(R, Q, [("oapl_v2", "imit_v2_480"), ("oapl_v2", "tis_v2"), ("ggpo_v2", "imit_v2_480")] + [(a, "base_v2") for a in ARMS])
    if T == "C":
        print("TABLE C. Extensions, HotpotQA test (1,000)"); Q = sorted(pq(f"{MAIN}/base_v2"))
        X = {a: seeds(EXT, a) for a in ("imit_allpos", "imit_to_oapl")}
        R = {"imit_v2_480": seeds(MAIN, "imit_v2_480"), "oapl_v2": seeds(MAIN, "oapl_v2"), **X}; table(R, Q); print()
        pairs(R, Q, [("imit_allpos", "imit_v2_480"), ("imit_allpos", "oapl_v2"), ("imit_to_oapl", "imit_v2_480"), ("imit_to_oapl", "oapl_v2"), ("imit_to_oapl", "imit_allpos")]); print()
        curves(EXT, X)
    print()
