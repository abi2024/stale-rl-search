"""Zero-GPU audit of the v1 artifacts. Reads data/, the frozen rollouts and runs/; writes nothing but its report.

Usage: python scripts/diagnose_audit.py --data data --rollouts "rollouts/*.jsonl" --runs runs
"""
import argparse
import collections
import glob
import json
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.textnorm import normalize_answer as norm

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--rollouts", default="rollouts/*.jsonl")
ap.add_argument("--runs", default="runs")
ap.add_argument("--max_len", type=int, default=2048)
ap.add_argument("--reps", type=int, default=4000)
a = ap.parse_args()


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def pct(x, n):
    return "%.2f%%" % (100 * x / n if n else 0)


def dist(v):
    v = sorted(v)
    if not v:
        return "n=0"
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return "n=%d mean=%.1f median=%.1f p90=%d p95=%d" % (len(v), st.mean(v), st.median(v), q(.90), q(.95))


print("=" * 78); print("1. SPLIT CHECK"); print("=" * 78)
splits = {k: jl(os.path.join(a.data, k + ".jsonl")) for k in ("train", "tune", "test")}
for k, v in splits.items():
    lv = collections.Counter(d.get("level", "<not stored>") for d in v)
    print("%-5s questions=%d  level=%s  keys=%s" % (k, len(v), dict(lv), sorted(v[0].keys())))
corpus = {}
with open(os.path.join(a.data, "corpus.jsonl")) as f:
    for l in f:
        d = json.loads(l); corpus[d["title"]] = d["text"]
print("corpus paragraphs=%d" % len(corpus))
test = splits["test"]
gw = sorted(len(corpus[t].split()) for q in test for t in q["gold_titles"] if t in corpus)
missing = sum(t not in corpus for q in test for t in q["gold_titles"])
print("gold passages of test questions: n=%d missing_from_corpus=%d words median=%.0f mean=%.1f p95=%d max=%d" % (
    len(gw), missing, st.median(gw), st.mean(gw), gw[int(.95 * len(gw))], gw[-1]))
print("gold passages longer than 80 words: %s ; longer than 150: %s ; longer than 250: %s" % (
    pct(sum(w > 80 for w in gw), len(gw)), pct(sum(w > 150 for w in gw), len(gw)), pct(sum(w > 250 for w in gw), len(gw))))

print(); print("=" * 78); print("2. PASSAGE TRUNCATION AUDIT (test.jsonl; answer as substring of gold passages)"); print("=" * 78)
cont = {}
for T in (80, 150, 250, None):
    c = 0
    for q in test:
        g = norm(q["answer"])
        txt = " ".join(t + " " + " ".join(corpus.get(t, "").split()[:T]) for t in q["gold_titles"])
        c += bool(g) and g in norm(txt)
    cont[T] = c
    print("passage_words=%-5s answer contained in gold passages: %d / %d (%s)" % ("full" if T is None else T, c, len(test), pct(c, len(test))))
print("recoverable answers lost purely to truncation at 80 words: %d (%s of test); at 150: %d; at 250: %d" % (
    cont[None] - cont[80], pct(cont[None] - cont[80], len(test)), cont[None] - cont[150], cont[None] - cont[250]))

print(); print("=" * 78); print("3. FROZEN ROLLOUTS AUDIT"); print("=" * 78)
N = long_ids = ans_cut = empty = empty_cap = extra_span = no_span = 0
tok = {1: [], 0: []}
by_ns = collections.defaultdict(lambda: [0, 0.0, 0])
by_q = collections.defaultdict(lambda: [0, 0])
files = sorted(glob.glob(a.rollouts))
for fp in files:
    with open(fp) as f:
        for l in f:
            r = json.loads(l); N += 1
            sp = r["spans"]
            long_ids += len(r["ids"]) > a.max_len
            if sp:
                ans_cut += sp[-1][1] > a.max_len
            else:
                no_span += 1
            if r["answer"] == "":
                empty += 1
                empty_cap += bool(sp) and (sp[-1][1] - sp[-1][0]) >= 63
            extra_span += len(sp) > r["n_search"] + 1
            at = sum(e - s for s, e in sp)
            rw = 1 if r["reward"] > 0 else 0
            tok[rw].append(at)
            b = by_ns[r["n_search"]]; b[0] += 1; b[1] += rw; b[2] += at
            by_q[r["qid"]][0] += 1; by_q[r["qid"]][1] += rw
print("files=%s" % files)
print("total rollouts=%d  questions=%d" % (N, len(by_q)))
print("len(ids) > %d (truncated by the trainer): %d (%s)" % (a.max_len, long_ids, pct(long_ids, N)))
print("final span ends beyond %d (answer span cut off in training): %d (%s)" % (a.max_len, ans_cut, pct(ans_cut, N)))
print("rollouts with no model-written span: %d" % no_span)
print("empty answer: %d (%s); of those, last span >= 63 tokens (hit max_new_tokens=64): %d (%s)" % (
    empty, pct(empty, N), empty_cap, pct(empty_cap, empty)))
print("len(spans) > n_search + 1 (rejected extra search turn recorded): %d (%s)" % (extra_span, pct(extra_span, N)))
print("agent tokens, reward=1: %s" % dist(tok[1]))
print("agent tokens, reward=0: %s" % dist(tok[0]))
print("by n_search:  n_search  count   EM%%   mean_agent_tokens")
for k in sorted(by_ns):
    c, rw, at = by_ns[k]
    print("              %8d  %5d  %5.1f  %8.1f" % (k, c, 100 * rw / c, at / c))
mixed = {q: v for q, v in by_q.items() if 0 < v[1] < v[0]}
kd = collections.Counter(v[1] for v in mixed.values())
print("mixed-outcome questions=%d (never right=%d, always right=%d)" % (
    len(mixed), sum(v[1] == 0 for v in by_q.values()), sum(v[1] == v[0] for v in by_q.values())))
print("right rollouts k out of 16 among mixed questions: " + " ".join("k=%d:%d" % (k, kd[k]) for k in sorted(kd)))
print("k=1: %d (%s)  k=15: %d (%s)  k<=2 or k>=14: %d (%s)" % (
    kd[1], pct(kd[1], len(mixed)), kd[15], pct(kd[15], len(mixed)),
    sum(c for k, c in kd.items() if k <= 2 or k >= 14), pct(sum(c for k, c in kd.items() if k <= 2 or k >= 14), len(mixed))))
print("stratified sampling (v1) forces 1 right + 1 wrong into every group of 8. Right share of a v1 group versus the truth:")
for k in (1, 2, 8, 14, 15):
    exp_right = 1 + 6 * (k - 1) / 14
    print("   k=%2d of 16: true share %.3f, expected share in a v1 group of 8 %.3f; the same forced rollout is in every seed's group: %s" % (
        k, k / 16, exp_right / 8, "yes" if k in (1, 15) else "no"))

print(); print("=" * 78); print("4. TEST OUTPUT DECOMPOSITION"); print("=" * 78)
tq = {q["qid"]: q for q in test}


def pq(run):
    return {d["qid"]: d for d in jl(os.path.join(a.runs, run, "test_per_question.jsonl"))}


names = [n for n in ["base", "base_search2", "base_search3"] if os.path.exists(os.path.join(a.runs, n, "test_per_question.jsonl"))]
names += sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(a.runs, "*_s[0-9]", "test_per_question.jsonl")))
R = {n: pq(n) for n in names}
base = R["base"]; qids = sorted(base)
print("%-13s %5s %7s %6s %6s %6s %6s %6s  %s" % ("run", "EM%", "Substr%", "Words", "Empty%", "Cap4%", "Fixed", "Broke", "Broke = empty / hit_cap4 / substr_verbose / other"))
for n in names:
    r = R[n]; ids = [q for q in qids if q in r]
    em = sum(r[q]["em"] for q in ids)
    sub = sum(bool(norm(tq[q]["answer"])) and norm(tq[q]["answer"]) in norm(r[q]["answer"] or "") for q in ids)
    words = st.mean(len((r[q]["answer"] or "").split()) for q in ids)
    emp = sum((r[q]["answer"] or "") == "" for q in ids)
    cap = sum(r[q]["n_search"] >= 4 for q in ids)
    fixed = [q for q in ids if base[q]["em"] == 0 and r[q]["em"] == 1]
    broke = [q for q in ids if base[q]["em"] == 1 and r[q]["em"] == 0]
    b = collections.Counter()
    for q in broke:
        ans = r[q]["answer"] or ""
        if ans == "": b["empty"] += 1
        elif r[q]["n_search"] >= 4: b["cap"] += 1
        elif norm(tq[q]["answer"]) in norm(ans): b["sub"] += 1
        else: b["other"] += 1
    print("%-13s %5.1f %7.1f %6.2f %6.1f %6.1f %6d %6d  %d / %d / %d / %d" % (
        n, 100 * em / len(ids), 100 * sub / len(ids), words, 100 * emp / len(ids), 100 * cap / len(ids),
        len(fixed), len(broke), b["empty"], b["cap"], b["sub"], b["other"]))
print()
print("Examples: base right, RL arm wrong")
shown = 0
for arm in ("oapl_s1", "ggpo_s1"):
    if arm not in R:
        continue
    k = 0
    for q in qids:
        if base[q]["em"] == 1 and R[arm][q]["em"] == 0:
            print("- [%s] Q: %s" % (arm, tq[q]["question"]))
            print("    gold: %r | base: %r (searches %d) | %s: %r (searches %d)" % (
                tq[q]["answer"], base[q]["answer"], base[q]["n_search"], arm, R[arm][q]["answer"], R[arm][q]["n_search"]))
            k += 1; shown += 1
            if k == 5:
                break
print("examples shown: %d" % shown)

print(); print("=" * 78); print("5. STATISTICAL AUDIT"); print("=" * 78)
arms = {x: [R["%s_s%d" % (x, s)] for s in range(3) if "%s_s%d" % (x, s) in R] for x in ("imit", "grpo", "oapl", "ggpo")}
for x, rs in arms.items():
    e = [100 * sum(r[q]["em"] for q in qids) / len(qids) for r in rs]
    if len(e) > 1:
        print("%-5s test EM per seed %s  mean %.2f  pstdev %.2f  stdev (sample) %.2f" % (x, ["%.1f" % v for v in e], st.mean(e), st.pstdev(e), st.stdev(e)))
try:
    import numpy as np
    M = {x: np.array([[r[q]["em"] for q in qids] for r in rs]) for x, rs in arms.items() if rs}
    rng = np.random.default_rng(0); nq = len(qids)
    print("paired differences, 95%% intervals, %d bootstrap reps" % a.reps)
    for x, y in [("oapl", "grpo"), ("ggpo", "grpo"), ("oapl", "imit"), ("ggpo", "imit"), ("imit", "grpo")]:
        if x not in M or y not in M:
            continue
        d = M[x].mean(0) - M[y].mean(0)
        qi = rng.integers(0, nq, size=(a.reps, nq))
        qb = np.sort(d[qi].mean(1))
        hb = np.empty(a.reps)
        for i in range(a.reps):
            sx = rng.integers(0, M[x].shape[0], M[x].shape[0]); sy = rng.integers(0, M[y].shape[0], M[y].shape[0])
            qs = qi[i]
            hb[i] = M[x][sx][:, qs].mean() - M[y][sy][:, qs].mean()
        hb.sort()
        lo, hi = int(.025 * a.reps), int(.975 * a.reps)
        print("  %s - %s  %+5.2f  question-only [%+5.2f, %+5.2f]  hierarchical (seeds and questions) [%+5.2f, %+5.2f]" % (
            x, y, 100 * d.mean(), 100 * qb[lo], 100 * qb[hi], 100 * hb[lo], 100 * hb[hi]))
except ImportError:
    print("numpy not available; bootstrap skipped")
