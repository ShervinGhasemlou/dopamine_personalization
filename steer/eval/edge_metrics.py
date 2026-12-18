"""Cost ledger: trainable params, optimizer-state bytes, peak GPU mem, wall-clock,
tokens/sec before vs after adaptation.
"""

import time
from typing import List

import torch


def count_trainable(params: List[torch.nn.Parameter]) -> int:
    return int(sum(p.numel() for p in params))


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return int(total)


def reset_peak_mem(device: str = "cuda") -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_mem_bytes(device: str = "cuda") -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(device))
    return 0


@torch.no_grad()
def measure_tok_per_s(
    model: torch.nn.Module,
    tok,
    prompt: str,
    device: str,
    prefix: str = "",
    n_tokens: int = 64,
) -> float:
    enc = tok(prefix + prompt, return_tensors="pt").to(device)
    # warmup
    model.generate(
        **enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    t0 = time.time()
    out = model.generate(
        **enc, max_new_tokens=n_tokens, do_sample=False, pad_token_id=tok.pad_token_id
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    dt = time.time() - t0
    generated = out.shape[1] - enc["input_ids"].shape[1]
    return generated / dt if dt > 0 else 0.0


class Stopwatch:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t0
