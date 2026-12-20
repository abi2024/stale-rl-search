"""Environment: owns the corpus, the search tool and the reward.

The agent never sees gold answers or gold passages. It only receives the
question text and the passages returned by `search`.
"""
import json
import re
from dataclasses import dataclass

import bm25s

from .textnorm import exact_match, f1_score


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    gold_titles: list


def load_questions(path):
    out = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            out.append(Question(d["qid"], d["question"], d["answer"], d.get("gold_titles", [])))
    return out


class SearchEnv:
    def __init__(self, corpus_path, top_k=3, passage_words=80):
        self.titles, self.texts = [], []
        with open(corpus_path) as f:
            for line in f:
                d = json.loads(line)
                self.titles.append(d["title"])
                self.texts.append(d["text"])
        self.top_k, self.passage_words = top_k, passage_words
        docs = [f"{t}. {x}" for t, x in zip(self.titles, self.texts)]
        self.retriever = bm25s.BM25()
        self.retriever.index(bm25s.tokenize(docs, stopwords="en", show_progress=False), show_progress=False)

    def search(self, queries):
        """Deterministic keyword search. Returns (observation text, hit titles) per query."""
        out = []
        for q in queries:
            toks = bm25s.tokenize([q], stopwords="en", show_progress=False)
            if len(toks.vocab) == 0 or len(toks.ids[0]) == 0:
                out.append(("No results.", []))
                continue
            k = min(self.top_k, len(self.texts))
            idx, _ = self.retriever.retrieve(toks, k=k, show_progress=False)
            parts, titles = [], []
            for rank, i in enumerate(idx[0]):
                body = " ".join(self.texts[i].split()[: self.passage_words])
                parts.append(f"[{rank + 1}] {self.titles[i]}: {body}")
                titles.append(self.titles[i])
            out.append(("\n".join(parts), titles))
        return out

    @staticmethod
    def reward(pred, question):
        """Training reward: 1 for a normalized exact match, else 0."""
        return exact_match(pred, question.answer)

    @staticmethod
    def f1(pred, question):
        return f1_score(pred, question.answer)


_SEARCH = re.compile(r"<search>(.*?)</search>", re.S)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)


def parse_action(text):
    """Returns ('answer', str) | ('search', str) | ('invalid', '')."""
    m = _ANSWER.search(text)
    if m:
        return "answer", m.group(1).strip()
    m = _SEARCH.search(text)
    if m and m.group(1).strip():
        return "search", m.group(1).strip()
    return "invalid", ""
