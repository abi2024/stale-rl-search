"""Model loading: base model plus a LoRA adapter (all arms use the same adapter shape)."""
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(name, dtype="bfloat16"):
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype) if cuda else torch.float32)
    if cuda:
        model = model.to("cuda")
    model.eval()
    return model


def add_lora(model, r=16, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=list(targets), task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.eval()
    return model
