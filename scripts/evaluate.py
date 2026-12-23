"""Scores the untrained model, or a trained adapter (--adapter), on a question split."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.env import SearchEnv, load_questions
from sars.modeling import load_base, load_tokenizer
from sars.trainer import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--no_search", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--system_extra", default="", help="sentence appended to the system prompt (prompt-only controls)")
    ap.add_argument("--passage_words", type=int, default=80)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    lim = ap.add_mutually_exclusive_group()
    lim.add_argument("--strict_limit", dest="strict_limit", action="store_true", default=True)
    lim.add_argument("--legacy_limit", dest="strict_limit", action="store_false", help="v1 search-limit behaviour")
    ap.add_argument("--adapter", default="", help="trained LoRA adapter folder; empty = untrained model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qs = load_questions(os.path.join(a.data, f"{a.split}.jsonl"))[: a.n]
    env = SearchEnv(os.path.join(a.data, "corpus.jsonl"), passage_words=a.passage_words)
    tok, model = load_tokenizer(a.model), load_base(a.model)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        model.eval()
    summary, per_q = evaluate(model, tok, env, qs, batch_size=a.batch, search=not a.no_search,
                               system_extra=a.system_extra, max_new_tokens=a.max_new_tokens,
                               strict_limit=a.strict_limit)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump({"config": vars(a), "test": summary}, f, indent=1)
    with open(os.path.join(a.out, "test_per_question.jsonl"), "w") as f:
        for r in per_q:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
