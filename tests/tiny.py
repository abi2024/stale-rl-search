"""A tiny random model and tokenizer so the whole pipeline can run on a laptop CPU with no downloads."""
import json
import os

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def tiny_tokenizer():
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<pad>", "<|im_start|>", "<|im_end|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    text = ["<search>capital of france</search> <answer>Paris</answer> question answer search system user assistant"] * 20
    t.train_from_iterator(text, tr)
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<|im_end|>")
    tok.chat_template = CHATML
    return tok


def tiny_model(tok, seed=0):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=len(tok), n_positions=2048, n_embd=48, n_layer=2, n_head=2,
                     bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    return GPT2LMHeadModel(cfg).eval()


def tiny_data(dirname):
    os.makedirs(dirname, exist_ok=True)
    corpus = [("Paris", "Paris is the capital of France."), ("Berlin", "Berlin is the capital of Germany."),
              ("Seine", "The Seine is a river that flows through Paris."),
              ("Rhine", "The Rhine flows through Germany."), ("Rome", "Rome is the capital of Italy."),
              ("Tiber", "The Tiber is a river in Rome.")]
    with open(os.path.join(dirname, "corpus.jsonl"), "w") as f:
        for t, x in corpus:
            f.write(json.dumps({"title": t, "text": x}) + "\n")
    qs = [("q1", "Which river flows through the capital of France?", "Seine", ["Paris", "Seine"]),
          ("q2", "Which river is in the capital of Italy?", "Tiber", ["Rome", "Tiber"]),
          ("q3", "What is the capital of Germany?", "Berlin", ["Berlin"]),
          ("q4", "What is the capital of France?", "Paris", ["Paris"])]
    for split in ("train", "tune", "test"):
        with open(os.path.join(dirname, f"{split}.jsonl"), "w") as f:
            for qid, q, a, g in qs:
                f.write(json.dumps({"qid": qid, "question": q, "answer": a, "gold_titles": g}) + "\n")
