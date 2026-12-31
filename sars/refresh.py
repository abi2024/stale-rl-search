"""One refresh: save the adapter that will write the new attempts, free the GPU for whoever generates
them, take the GPU back, and hand the trainer groups built from the new attempts.

The trainer stays alive throughout, so its optimizer state, step count and group order carry over.
"""
import asyncio
import gc
import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import torch

from .trainer import build_groups


def refresh_seed(seed, update):
    """The rollout seed for the refresh after `update`: fixed by (arm seed, update) and different between them,
    so two refreshes of one run never send the same sampling seeds."""
    digest = hashlib.sha256(f"refresh|{seed}|{update}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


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

    `generate(adapter_dir, adapter_name, update=update)` writes the new attempts with that adapter and returns
    them as a list of rollouts. Each refresh gets its own adapter name, so no prefix cache entry from an older adapter can match.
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
            rollouts = generate(adapter_dir, name, update=update)
        finally:
            reclaim(model, device)
        groups = build_groups(rollouts, m=m, seed=seed, mode=mode)
        record = {"update": update, "adapter_name": name, "adapter_sha256": sha, "n_attempts": len(rollouts),
                  "n_groups": len(groups), "seconds": time.time() - t0}
        (adapter_dir / "refresh.json").write_text(json.dumps(record, indent=1))
        log(f"refresh {name}: {len(rollouts)} attempts, {len(groups)} groups, {record['seconds']:.0f} s")
        return groups

    return refresh_fn


class ServerProcess:
    """Runs a server command until the block ends. Entering waits for `<base_url>/health` to answer 200."""

    def __init__(self, argv, base_url, *, log_path, cwd=None, env=None, start_timeout=900.0, poll=1.0):
        self.argv, self.url, self.log_path = list(argv), base_url.rstrip("/"), Path(log_path)
        self.cwd, self.env, self.start_timeout, self.poll = cwd, env, start_timeout, poll
        self.proc = None

    def _healthy(self):
        try:
            return urllib.request.urlopen(self.url + "/health", timeout=5).status == 200
        except OSError:
            return False

    def _tail(self):
        return self.log_path.read_text(errors="replace")[-2000:]

    def __enter__(self):
        self._log = open(self.log_path, "w")
        env = dict(os.environ if self.env is None else self.env)
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)   # the trainer's allocator setting is not the server's
        self.proc = subprocess.Popen(self.argv, stdout=self._log, stderr=subprocess.STDOUT, cwd=self.cwd,
                                     env=env, start_new_session=True)
        deadline = time.time() + self.start_timeout
        while not self._healthy():
            if self.proc.poll() is not None:
                self._log.close()
                raise RuntimeError(f"server exited with code {self.proc.returncode} before answering:\n{self._tail()}")
            if time.time() > deadline:
                self.__exit__(None, None, None)
                raise RuntimeError(f"server did not answer within {self.start_timeout:.0f} s:\n{self._tail()}")
            time.sleep(self.poll)
        return self

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self._log.close()


def vllm_generate(questions, tok, env, *, serve_argv, base_url, config, cwd=None, server_env=None,
                  start_timeout=900.0, **rollout_kw):
    """Returns `generate(adapter_dir, name)` for `make_refresh_fn`.

    `serve_argv(adapter_dir, name)` is the command that serves that adapter under that name. `workers` and
    `worker_setup` go to `run_and_record`: several client processes sharing `concurrency`. The attempts and
    the server log are left in `adapter_dir`. A refresh in which any attempt failed is refused, because the
    trainer would otherwise learn from a different set of questions than the frozen arm did.
    """
    from .vllm_client import VLLMEngine, run_and_record

    arm_seed = rollout_kw.pop("seed", 0)

    async def _run(name, out, update):
        engine = VLLMEngine(base_url, name)
        seed = arm_seed if update is None else refresh_seed(arm_seed, update)
        try:
            return await run_and_record(engine, tok, env, questions, out,
                                        config={**config, "adapter_name": name, "arm_seed": arm_seed,
                                                "refresh_update": update},
                                        seed=seed, **rollout_kw)
        finally:
            await engine.aclose()

    def generate(adapter_dir, name, update=None):
        adapter_dir = Path(adapter_dir)
        with ServerProcess(serve_argv(adapter_dir, name), base_url, log_path=adapter_dir / "server.log", cwd=cwd,
                           env=server_env, start_timeout=start_timeout):
            rollouts, errors, _ = asyncio.run(_run(name, adapter_dir / "rollouts", update))
        if errors:
            raise RuntimeError(f"{len(errors)} of {len(rollouts) + len(errors)} attempts failed; see "
                               f"{adapter_dir / 'rollouts' / 'errors.jsonl'}")
        return rollouts

    return generate


def vllm_serve_argv(vllm_bin, model, *, port, gpu_frac, max_model_len, lora_rank):
    """The `vllm serve` command used for every refresh; only the adapter name and path change."""
    def argv(adapter_dir, name):
        return [vllm_bin, "serve", model, "--dtype", "bfloat16", "--port", str(port),
                "--gpu-memory-utilization", str(gpu_frac), "--max-model-len", str(max_model_len),
                "--enable-lora", "--max-loras", "2", "--max-lora-rank", str(lora_rank),
                "--lora-modules", f"{name}={adapter_dir}", "--enable-prompt-tokens-details",
                "--generation-config", "vllm"]
    return argv
