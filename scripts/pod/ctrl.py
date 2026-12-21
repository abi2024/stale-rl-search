"""Paired comparisons for the search-more prompt controls against the trained arms (seed-averaged)."""
import json, random, collections
def pq(run): return {d["qid"]: d for d in map(json.loads, open("runs/%s/test_per_question.jsonl" % run))}
base = pq("base"); q = sorted(base)
def avg(arm):
    rs=[pq("%s_s%d"%(arm,s)) for s in range(3)]
    return {i: sum(r[i]["em"] for r in rs)/3 for i in q}
S = {"base": {i: base[i]["em"] for i in q}, "search2": {i: pq("base_search2")[i]["em"] for i in q}, "search3": {i: pq("base_search3")[i]["em"] for i in q}}
for a in ["imit","grpo","oapl","ggpo"]: S[a]=avg(a)
def boot(x,y,n=1000):
    d=[S[x][i]-S[y][i] for i in q]; rng=random.Random(0); m=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(n))
    return "%s - %s %+.1f [%+.1f, %+.1f]" % (x,y,100*sum(d)/len(d),100*m[int(.025*n)],100*m[int(.975*n)])
for x,y in [("search2","base"),("search3","base"),("search3","grpo"),("imit","search3"),("oapl","search3"),("ggpo","search3")]: print(boot(x,y), flush=True)
s3=pq("base_search3")
print("search3 search-count dist", sorted(collections.Counter(s3[i]["n_search"] for i in q).items()))
