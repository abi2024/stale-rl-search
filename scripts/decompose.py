"""Where does each arm's gain come from? Uses per-question test outputs (seed-pooled).

A question the untrained model got wrong and the trained model got right is a "fix".
If the untrained answer already overlapped the gold answer (F1 >= 0.5) the fix is mostly answer
format; if it did not (F1 = 0) the fix needed a different answer, i.e. better evidence.
"""
import json, os, statistics as st
def pq(run): return {d["qid"]: d for d in map(json.loads, open("runs/%s/test_per_question.jsonl" % run))}
base = pq("base"); qids = sorted(base)
wl = lambda r: st.mean(len(str(r[q]["answer"] or "").split()) for q in qids)
print("untrained: mean answer length %.2f words; answers over 5 words %.1f%%" % (wl(base), 100 * st.mean(len(str(base[q]["answer"] or "").split()) > 5 for q in qids)))
print("arm   | answer words | >5 words %% | fixes/1000 | of fixes: format (base F1>=.5) | partial (0<F1<.5) | new answer (F1=0) | breaks/1000 | EM when same #searches as base | EM gain where arm searched more")
for a in ["imit", "grpo", "oapl", "ggpo"]:
    rows = []
    for s in range(3):
        r = pq("%s_s%d" % (a, s))
        fix = [q for q in qids if base[q]["em"] == 0 and r[q]["em"] == 1]
        brk = [q for q in qids if base[q]["em"] == 1 and r[q]["em"] == 0]
        fmt = sum(base[q]["f1"] >= 0.5 for q in fix); par = sum(0 < base[q]["f1"] < 0.5 for q in fix); new = sum(base[q]["f1"] == 0 for q in fix)
        same = [q for q in qids if r[q]["n_search"] == base[q]["n_search"]]; more = [q for q in qids if r[q]["n_search"] > base[q]["n_search"]]
        g = lambda sel: 100 * sum(r[q]["em"] - base[q]["em"] for q in sel) / max(len(sel), 1)
        rows.append((wl(r), 100 * st.mean(len(str(r[q]["answer"] or "").split()) > 5 for q in qids), len(fix), fmt, par, new, len(brk), len(same), g(same), len(more), g(more)))
    m = [st.mean(x[i] for x in rows) for i in range(11)]
    print("%-5s | %.2f | %.1f | %.0f | %.0f (%.0f%%) | %.0f | %.0f (%.0f%%) | %.0f | n=%.0f gain %+.1f | n=%.0f gain %+.1f" % (a, m[0], m[1], m[2], m[3], 100 * m[3] / m[2], m[4], m[5], 100 * m[5] / m[2], m[6], m[7], m[8], m[9], m[10]))
