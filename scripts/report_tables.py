"""Builds every numeric row of Tables 2-5 of report/report.tex from the result files.
`python scripts/report_tables.py fill` replaces the @@NAME@@ marks in report/report.tex.in -> report/report.tex
`python scripts/report_tables.py check` rebuilds the rows and asserts each one is in report/report.tex."""
import json, os, re, statistics as st, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
M, E, W = "results/v2_main", "results/v2_ext", "results/v2_ext/ood_2wiki"
V1 = json.load(open("results/main_runs.json")); REPS = 4000
def pq(d): return {(x := json.loads(l))["qid"]: x for l in open(d + "/test_per_question.jsonl")}
def runs(root, a): return [pq(f"{root}/{a}")] if a == "base_v2" else [pq(f"{root}/{a}_s{s}") for s in range(3)]
def five(r):
    n = len(r); g = [x for x in r.values() if x["gold_found"]]; assert n == 1000
    return [100*sum(x["em"] for x in r.values())/n, 100*sum(x["f1"] for x in r.values())/n, sum(x["n_search"] for x in r.values())/n,
            100*len(g)/n, 100*sum(x["em"] for x in g)/len(g)]
def pm(v, d): return f"${st.mean(v):.{d}f} \\pm {st.stdev(v):.{d}f}$" if len(v) > 1 else f"{v[0]:.{d}f}"
def row(label, root, a):
    c = list(zip(*[five(r) for r in runs(root, a)])); k = 1 if a == "base_v2" else 2
    return f"{label} & " + " & ".join([pm(c[0], k), pm(c[1], k), f"{st.mean(c[2]):.2f}", pm(c[3], k), pm(c[4], k)]) + r" \\"
sg = lambda v: f"{v:+.2f}"
def line(label, d, q, h): return f"{label} & ${sg(d)}$ & [${sg(q[0])}$, ${sg(q[1])}$] & [${sg(h[0])}$, ${sg(h[1])}$] \\\\"
def diffs(groups, P):      # same resampling order as scripts/summarize_ext.py, so the intervals match it exactly
    A = {k: runs(*v) for k, v in groups.items()}; Q = sorted(next(iter(A.values()))[0]); n = len(Q)
    rng = np.random.default_rng(0); qi = rng.integers(0, n, (REPS, n)); lo, hi = int(.025*REPS), int(.975*REPS); out = []
    X = {k: np.array([[r[q]["em"] for q in Q] for r in v]) for k, v in A.items()}
    for label, x, y in P:
        d = X[x].mean(0) - X[y].mean(0); qb = np.sort(d[qi].mean(1)); h = np.empty(REPS)
        for i in range(REPS):
            sx, sy = rng.integers(0, len(X[x]), len(X[x])), rng.integers(0, len(X[y]), len(X[y]))
            h[i] = (X[x][sx].mean(0) - X[y][sy].mean(0))[qi[i]].mean()
        h.sort(); out.append(line(label, 100*d.mean(), (100*qb[lo], 100*qb[hi]), (100*h[lo], 100*h[hi])))
    return "\n".join(out)
def v1row(label, a):
    t = [V1["runs"][f"{a}_s{s}"]["test"] for s in range(3)]; m = lambda k: st.mean(x[k] for x in t)
    return f"{label} & {pm([x['em'] for x in t], 1)} & {m('f1'):.1f} & {m('searches_per_q'):.2f} & {m('gold_found_share'):.1f} \\\\"
def build():
    b, nb, s3 = V1["base"], V1["base_nosearch"], V1["followups"]["base_search3"]; T = {}
    T["V1"] = "\n".join([f"Untrained, search disabled & {nb['em']:.1f} & {nb['f1']:.1f} & 0 & -- \\\\",
        f"Untrained & {b['em']:.1f} & {b['f1']:.1f} & {b['searches_per_q']:.2f} & {b['gold_found_share']:.1f} \\\\",
        f"Untrained, search-3 prompt & {s3['em']:.1f} & {s3['f1']:.1f} & {s3['searches_per_q'] + 1e-9:.2f} & {s3['gold_found_share']:.1f} \\\\",
        v1row("Clipped GRPO", "grpo"), v1row("Imitation", "imit"), v1row("OAPL v1", "oapl"), v1row("GGPO v1", "ggpo")])
    txt = open("results/v1_audit_diagnostics.txt").read(); out = []
    for label, x, y in [("OAPL $-$ GRPO", "oapl", "grpo"), ("GGPO $-$ GRPO", "ggpo", "grpo"), ("Imitation $-$ GRPO", "imit", "grpo"), ("OAPL $-$ imitation", "oapl", "imit"), ("GGPO $-$ imitation", "ggpo", "imit")]:
        v = [float(z) for z in re.findall(r"[+-]\d+\.\d+", re.search(rf"  {x} - {y} .*", txt)[0])]; out.append(line(label, v[0], v[1:3], v[3:5]))
    T["V1D"] = "\n".join(out)
    T["MAIN"] = "\n".join([row("Untrained", M, "base_v2"), row("TIS-GRPO", M, "tis_v2"), row("Imitation, 480 updates", M, "imit_v2_480"), row("GGPO v2", M, "ggpo_v2"), row("OAPL v2", M, "oapl_v2")])
    G = {a: (M, a) for a in ("base_v2", "imit_v2_480", "tis_v2", "oapl_v2", "ggpo_v2")}
    T["MAIND"] = diffs(G, [("OAPL $-$ imitation", "oapl_v2", "imit_v2_480"), ("GGPO $-$ imitation", "ggpo_v2", "imit_v2_480"), ("OAPL $-$ TIS-GRPO", "oapl_v2", "tis_v2"),
        ("GGPO $-$ TIS-GRPO", "ggpo_v2", "tis_v2"), ("Imitation $-$ TIS-GRPO", "imit_v2_480", "tis_v2"), ("OAPL $-$ GGPO", "oapl_v2", "ggpo_v2")])
    T["EXT"] = "\n".join([row("Imitation, 480 updates", M, "imit_v2_480"), row("Imitation (all)", E, "imit_allpos"), row("OAPL v2", M, "oapl_v2"), row(r"Imitation$\rightarrow$OAPL", E, "imit_to_oapl")])
    G = {"i": (M, "imit_v2_480"), "o": (M, "oapl_v2"), "a": (E, "imit_allpos"), "w": (E, "imit_to_oapl")}
    T["EXTD"] = diffs(G, [("Imitation (all) $-$ imitation", "a", "i"), ("Imitation (all) $-$ OAPL", "a", "o"), (r"Imitation$\rightarrow$OAPL $-$ imitation", "w", "i"), (r"Imitation$\rightarrow$OAPL $-$ OAPL", "w", "o")])
    T["OOD"] = "\n".join(row(l, W, a) for l, a in [("Untrained", "base_v2"), ("TIS-GRPO", "tis_v2"), ("GGPO v2", "ggpo_v2"), ("OAPL v2", "oapl_v2"), ("Imitation, 480 updates", "imit_v2_480")])
    G = {a: (W, a) for a in ("base_v2", "imit_v2_480", "tis_v2", "oapl_v2", "ggpo_v2")}
    T["OODD"] = diffs(G, [("OAPL $-$ imitation", "oapl_v2", "imit_v2_480"), ("OAPL $-$ TIS-GRPO", "oapl_v2", "tis_v2"), ("GGPO $-$ imitation", "ggpo_v2", "imit_v2_480")])
    return T
T = build()
if sys.argv[1] == "fill":
    s = open("report/report.tex.in").read()
    for k, v in T.items():
        assert s.count(f"@@{k}@@") == 1, k; s = s.replace(f"@@{k}@@", v)
    assert "@@" not in s; open("report/report.tex", "w").write(s); print("\n\n".join(f"{k}\n{v}" for k, v in T.items()))
else:
    s = open("report/report.tex").read(); n = 0
    for k, v in T.items():
        for l in v.split("\n"): assert l in s, (k, l); n += len(re.findall(r"\d+\.\d+", l))
    print(f"all {sum(len(v.splitlines()) for v in T.values())} table rows ({n} numbers) in report.tex match the result files")
