"""Builds fixed question splits and the local search corpus from HotpotQA (distractor setting).

Keeps hard questions with a non yes/no answer. The corpus is the pooled set of
paragraphs that ship with the selected questions.
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--n_tune", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    rng = random.Random(a.seed)

    def keep(ex, need_hard):
        return ex["answer"].strip().lower() not in ("yes", "no") and (not need_hard or ex["level"] == "hard")

    train_pool = [ex for ex in ds["train"] if keep(ex, True)]
    test_pool = [ex for ex in ds["validation"] if keep(ex, False)]
    rng.shuffle(train_pool)
    rng.shuffle(test_pool)
    splits = {"train": train_pool[: a.n_train], "tune": train_pool[a.n_train: a.n_train + a.n_tune],
              "test": test_pool[: a.n_test]}
    os.makedirs(a.out, exist_ok=True)
    corpus = {}
    for name, exs in splits.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for ex in exs:
                for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
                    corpus.setdefault(title, " ".join(s.strip() for s in sents))
                f.write(json.dumps({"qid": ex["id"], "question": ex["question"], "answer": ex["answer"],
                                    "gold_titles": sorted(set(ex["supporting_facts"]["title"]))}) + "\n")
        print(name, len(exs))
    with open(os.path.join(a.out, "corpus.jsonl"), "w") as f:
        for title, text in corpus.items():
            f.write(json.dumps({"title": title, "text": text}) + "\n")
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(vars(a) | {"corpus_size": len(corpus)}, f, indent=1)
    print("corpus paragraphs", len(corpus))


if __name__ == "__main__":
    main()
