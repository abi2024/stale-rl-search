"""Three-seed summary: per-arm means, and paired bootstrap intervals on seed-averaged differences."""
import glob, json, os, random, statistics as st, sys

ARMS = ["imit", "grpo", "oapl", "ggpo"]
def pq(run):
    return {d["qid"]: d for d in map(json.loads, open("runs/%s/test_per_question.jsonl" % run))}
base = pq("base")
qids = sorted(base)
runs = {a: [pq("%s_s%d" % (a, s)) for s in range(3) if os.path.exists("runs/%s_s%d/test_per_question.jsonl" % (a, s))] for a in ARMS}
res = {a: [json.load(open("runs/%s_s%d/result.json" % (a, s))) for s in range(len(runs[a]))] for a in ARMS}
def em(r, sel=None):
    sel = sel or qids
    return 100 * sum(r[q]["em"] for q in sel) / len(sel)
print("arm    seeds  test EM per seed        mean   sd (sample) | F1 mean | searches | gold found | best update per seed | tune last-minus-best per seed")
print("base       1  %-22s %5.1f      | %5.1f |" % ("%.1f" % em(base), em(base), 100 * sum(base[q].get("f1", 0) for q in qids) / len(qids)))
for a in ARMS:
    e = [em(r) for r in runs[a]]
    t = [x["test"] for x in res[a]]
    drop = ["%+.1f" % (x["curve"][-1]["em"] - x["best_tune"]["em"]) for x in res[a]]
    low = ["%.1f" % min(c["em"] for c in x["curve"]) for x in res[a]]
    print("%-6s %5d  %-22s %5.1f %4.1f | %5.1f | %5.2f | %5.1f | %s | %s | lowest tune ckpt %s" % (a, len(e), " ".join("%.1f" % v for v in e), st.mean(e), st.stdev(e) if len(e) > 1 else 0,
          st.mean(x["f1"] for x in t), st.mean(x["searches_per_q"] for x in t), st.mean(x["gold_found_share"] for x in t), [x["best_tune"]["update"] for x in res[a]], drop, low))
def avg(a):
    if a == "base": return {q: base[q]["em"] for q in qids}
    return {q: sum(r[q]["em"] for r in runs[a]) / len(runs[a]) for q in qids}
def boot(x, y, n=4000, seed=0):
    d = [x[q] - y[q] for q in qids]; rng = random.Random(seed); m = []
    for _ in range(n):
        m.append(sum(d[rng.randrange(len(d))] for _ in d) / len(d))
    m.sort(); return 100 * sum(d) / len(d), 100 * m[int(.025 * n)], 100 * m[int(.975 * n)]
def hier(x, y, n=4000, seed=0):
    """Hierarchical bootstrap: resample the 3 seeds of each arm and the test questions, both with replacement."""
    rng = random.Random(seed); m = []
    nx, ny = len(runs[x]), len(runs[y])
    for _ in range(n):
        sx = [rng.randrange(nx) for _ in range(nx)]; sy = [rng.randrange(ny) for _ in range(ny)]
        qs = rng.choices(qids, k=len(qids))
        ex = sum(runs[x][s][q]["em"] for s in sx for q in qs) / (nx * len(qs))
        ey = sum(runs[y][s][q]["em"] for s in sy for q in qs) / (ny * len(qs))
        m.append(ex - ey)
    m.sort(); return 100 * m[int(.025 * n)], 100 * m[int(.975 * n)]
print("\nSeed-averaged paired differences. q-only = bootstrap over test questions; hier = seeds and questions (95%):")
for x, y in [("oapl", "grpo"), ("ggpo", "grpo"), ("oapl", "imit"), ("ggpo", "imit"), ("ggpo", "oapl"), ("imit", "grpo"), ("imit", "base"), ("grpo", "base"), ("oapl", "base"), ("ggpo", "base")]:
    d, lo, hi = boot(avg(x), avg(y))
    if y == "base":
        print("  %s - %s  %+5.1f  q-only [%+5.1f, %+5.1f]" % (x, y, d, lo, hi)); continue
    hlo, hhi = hier(x, y)
    per = " | per seed: " + " ".join("%+.1f" % (em(runs[x][s]) - em(runs[y][s])) for s in range(min(len(runs[x]), len(runs[y]))))
    print("  %s - %s  %+5.1f  q-only [%+5.1f, %+5.1f]  hier [%+5.1f, %+5.1f]%s" % (x, y, d, lo, hi, hlo, hhi, per))
