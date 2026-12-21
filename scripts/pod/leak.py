"""Split audit: overlap between train, tuning and test questions, and whether gains depend on it."""
import json, glob, re, string, collections
def load(p): return [json.loads(l) for l in open(p)]
def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())
tr, tu, te = load("data/train.jsonl"), load("data/tune.jsonl"), load("data/test.jsonl")
S = {"train": tr, "tune": tu, "test": te}
print("sizes", {k: len(v) for k, v in S.items()})
ids = {k: set(q["qid"] for q in v) for k, v in S.items()}
qt = {k: set(norm(q["question"]) for q in v) for k, v in S.items()}
for a, b in [("train", "tune"), ("train", "test"), ("tune", "test")]:
    print(a, b, "shared ids", len(ids[a] & ids[b]), "shared question text", len(qt[a] & qt[b]))
print("dup question text inside test", len(te) - len(qt["test"]), "inside train", len(tr) - len(qt["train"]))
roll_q = set()
for f in glob.glob("rollouts/*.jsonl"):
    for l in open(f): roll_q.add(json.loads(l)["qid"])
print("rollout questions", len(roll_q), "not in train", len(roll_q - ids["train"]), "in tune", len(roll_q & ids["tune"]), "in test", len(roll_q & ids["test"]))
by = collections.defaultdict(list)
for f in glob.glob("rollouts/*.jsonl"):
    for l in open(f):
        r = json.loads(l); by[r["qid"]].append(r["reward"])
mixed = {q for q, v in by.items() if 0 < sum(v) < len(v)}
trm = [q for q in tr if q["qid"] in mixed]
print("mixed training questions", len(trm))
ans_tr, ans_mx = set(norm(q["answer"]) for q in tr), set(norm(q["answer"]) for q in trm)
gold_tr = set(t for q in tr for t in q["gold_titles"]); gold_mx = set(t for q in trm for t in q["gold_titles"])
def flags(q):
    return (norm(q["answer"]) in ans_mx, bool(set(q["gold_titles"]) & gold_mx), norm(q["answer"]) in ans_tr, bool(set(q["gold_titles"]) & gold_tr))
for name, qs in [("test", te), ("tune", tu)]:
    F = [flags(q) for q in qs]; n = len(qs)
    print(name, "answer also an answer in mixed-train %.1f%%" % (100*sum(f[0] for f in F)/n), "| gold paragraph shared with mixed-train %.1f%%" % (100*sum(f[1] for f in F)/n),
          "| answer in any train q %.1f%%" % (100*sum(f[2] for f in F)/n), "| gold para shared with any train q %.1f%%" % (100*sum(f[3] for f in F)/n),
          "| both answer and para shared (mixed) %.1f%%" % (100*sum(f[0] and f[1] for f in F)/n))
def pq(run): return {json.loads(l)["qid"]: json.loads(l)["em"] for l in open("runs/%s/test_per_question.jsonl" % run)}
base = pq("base")
tq = {q["qid"]: q for q in te}
for run in ["imit_s0", "grpo_s0", "oapl_s0", "ggpo_s0"]:
    try: r = pq(run)
    except OSError: continue
    for label, test in [("answer seen in ANY train question", lambda q: flags(q)[2]), ("answer NOT seen in any train question", lambda q: not flags(q)[2]),
                        ("gold para shared with any train", lambda q: flags(q)[3]), ("no shared gold para", lambda q: not flags(q)[3])]:
        sel = [i for i in r if test(tq[i])]
        print(run, label, "n=%d" % len(sel), "base %.1f -> %.1f (%+.1f)" % (100*sum(base[i] for i in sel)/len(sel), 100*sum(r[i] for i in sel)/len(sel), 100*sum(r[i]-base[i] for i in sel)/len(sel)))
cor = set(json.loads(l)["title"] for l in open("data/corpus.jsonl"))
print("corpus", len(cor), "test gold titles in corpus %.1f%%" % (100*sum(t in cor for q in te for t in q["gold_titles"])/sum(len(q["gold_titles"]) for q in te)))
print("meta", json.load(open("data/meta.json")))
