"""One refresh: save the adapter that will write the new attempts, free the GPU for whoever generates
them, take the GPU back, and hand the trainer groups built from the new attempts.

The trainer stays alive throughout, so its optimizer state, step count and group order carry over.
"""
import gc
import hashlib
import json
import time
from pathlib import Path

import torch

from .trainer import build_groups


def release_card(model):
    """Moves the model to main memory and returns the device it came from."""
    device = model.device
    model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return device


def reclaim_card(model, device):
    model.to(device)


def make_refresh_fn(run_dir, generate, *, m, seed, mode="stratified", release=release_card, reclaim=reclaim_card,
                    log=print):
    """Returns `refresh_fn(update, model)` for `train_run`.

    `generate(adapter_dir, adapter_name)` writes the new attempts with that adapter and returns them as a list
    of rollouts. Each refresh gets its own adapter name, so no prefix cache entry from an older adapter can match.
    """
    run_dir = Path(run_dir)

    def refresh_fn(update, model):
        name = f"refresh_u{update}"
        adapter_dir = run_dir / name
        model.save_pretrained(str(adapter_dir))
        sha = hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        t0 = time.time()
        device = release(model)
        try:
            rollouts = generate(adapter_dir, name)
        finally:
            reclaim(model, device)
        groups = build_groups(rollouts, m=m, seed=seed, mode=mode)
        record = {"update": update, "adapter_name": name, "adapter_sha256": sha, "n_attempts": len(rollouts),
                  "n_groups": len(groups), "seconds": time.time() - t0}
        (adapter_dir / "refresh.json").write_text(json.dumps(record, indent=1))
        log(f"refresh {name}: {len(rollouts)} attempts, {len(groups)} groups, {record['seconds']:.0f} s")
        return groups

    return refresh_fn
