"""Out-of-distribution test set: 1,000 questions of 2WikiMultihopQA in the same format as data/."""
import argparse, json, os, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_2wiki")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("framolfese/2WikiMultihopQA")
    pool = [ex for ex in ds["validation"] if ex["answer"].strip().lower() not in ("yes", "no")]
    print("validation", len(ds["validation"]), "after yes/no filter", len(pool))
    random.Random(a.seed).shuffle(pool)
    os.makedirs(a.out, exist_ok=True)
    corpus = {}
    with open(os.path.join(a.out, "test.jsonl"), "w") as f:
        for ex in pool[: a.n]:
            for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
                corpus.setdefault(title, " ".join(s.strip() for s in sents))
            f.write(json.dumps({"qid": ex["id"], "question": ex["question"], "answer": ex["answer"],
                                "gold_titles": sorted(set(ex["supporting_facts"]["title"]))}) + "\n")
    with open(os.path.join(a.out, "corpus.jsonl"), "w") as f:
        for title, text in corpus.items():
            f.write(json.dumps({"title": title, "text": text}) + "\n")
    print("test questions", len(pool[: a.n]), "corpus paragraphs", len(corpus))


if __name__ == "__main__":
    main()
