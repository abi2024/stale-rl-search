"""Writes a tiny random model plus toy data, for a no-download dry run of every script on a laptop."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer

out = sys.argv[1] if len(sys.argv) > 1 else "tiny"
tok = tiny_tokenizer()
tok.save_pretrained(os.path.join(out, "model"))
tiny_model(tok).save_pretrained(os.path.join(out, "model"))
tiny_data(os.path.join(out, "data"))
print("wrote", out)
