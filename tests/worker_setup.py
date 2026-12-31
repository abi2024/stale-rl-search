"""Module-level set-up functions for worker processes in tests: a worker builds its own tokenizer and index."""
import os

from sars.env import SearchEnv
from tests.tiny import tiny_tokenizer


def tiny_setup(dirname):
    return tiny_tokenizer(), SearchEnv(os.path.join(dirname, "corpus.jsonl"))


def broken_setup(dirname):
    raise RuntimeError("no index here")
