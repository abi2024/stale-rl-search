"""Results table plus paired bootstrap intervals between arms (same test questions)."""
import argparse
import glob
import json
import os
import random


def load(run):
    res = json.load(open(os.path.join(run, "result.json")))
    per_q = {}
    with open(os.path.join(run, "test_per_question.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            per_q[d["qid"]] = d["em"]
    return res, per_q


def paired_bootstrap(a, b, n=10000, seed=0):
    qids = sorted(set(a) & set(b))
    diffs = [a[q] - b[q] for q in qids]
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs))
    means.sort()
    return 100 * sum(diffs) / len(diffs), 100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/*")
    ap.add_argument("--reference", default="grpo", help="arm name (substring of run folder) to compare against")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    runs = {}
    for d in sorted(glob.glob(a.runs)):
        if os.path.exists(os.path.join(d, "test_per_question.jsonl")):
            runs[os.path.basename(d)] = load(d)
    print(f"{'run':28s} {'EM':>6s} {'F1':>6s} {'srch/q':>7s} {'0-srch%':>8s} {'best@':>6s}")
    for name, (res, _) in runs.items():
        t = res["test"]
        best = res.get("best_tune", {}).get("update", "-")
        print(f"{name:28s} {t['em']:6.1f} {t['f1']:6.1f} {t['searches_per_q']:7.2f} "
              f"{t['zero_search_share']:8.1f} {str(best):>6s}")
    refs = [n for n in runs if a.reference in n]
    for ref in refs:
        print(f"\nExact-match gap versus {ref} (paired bootstrap, 95% interval):")
        for name, (_, pq) in runs.items():
            if name != ref:
                d, lo, hi = paired_bootstrap(pq, runs[ref][1], n=a.boot)
                verdict = "gap" if (lo > 0 or hi < 0) and abs(d) >= 3 else "no detectable difference"
                print(f"  {name:28s} {d:+5.1f}  [{lo:+5.1f}, {hi:+5.1f}]  {verdict}")


if __name__ == "__main__":
    main()
