"""Inference / serving micro-benchmark (cheap, single-GPU, minutes).

Measures, on the primary model:
  * added per-token latency (tokens/sec) and peak serving memory for
    base / TauGate / ModeCode / IA3 / LoRA-unmerged / LoRA-merged, and
  * a multi-tenant batch test: K different users served in ONE forward via
    per-row broadcast of their (tau, gamma) vs merged-LoRA, which must serve
    users one merged model at a time.

Writes results/inference_bench.json. Pure measurement; no DB writes.
"""

import argparse
import json
import logging
import os
import time
from typing import Dict, List

import torch
from steer.baselines.ia3_ttl import make_ia3_model
from steer.baselines.lora_ttl import make_lora_model
from steer.common.config import (
    ensure_dirs,
    ModeCodeHP,
    MODELS,
    PRIMARY_MODEL,
    RESULTS_DIR,
    TauGateHP,
    TrainHP,
)
from steer.common.modeling import load_frozen_model
from steer.eval import edge_metrics as em
from steer.models.hooks import TauGateController
from steer.models.taugate_modules import taugate_apply

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("bench")

PROMPTS = [
    "Tell me about the ocean.",
    "What should I know about gravity?",
    "Give me an overview of the violin.",
    "Tell me about honeybees.",
    "Explain how volcanoes work.",
    "Describe the immune system.",
    "What is photosynthesis?",
    "Give me an overview of glaciers.",
]


@torch.no_grad()
def _bench_single(model, tok, device: str, n_tokens: int, repeats: int) -> Dict:
    """tok/s averaged over prompts/repeats + peak serving mem for one decode."""
    rates: List[float] = []
    em.reset_peak_mem(device)
    for _ in range(repeats):
        for p in PROMPTS:
            rates.append(em.measure_tok_per_s(model, tok, p, device, n_tokens=n_tokens))
    return {
        "tok_per_s_mean": float(sum(rates) / len(rates)),
        "tok_per_s_min": float(min(rates)),
        "tok_per_s_max": float(max(rates)),
        "peak_mem_bytes": em.peak_mem_bytes(device),
    }


def _attach_controller(base, tok, device, mode: str):
    """Attach a controller with a small *active* gain so the gate op runs (latency
    is independent of the actual gamma values; we just want the hook live)."""
    hp = (
        TauGateHP(gamma_init_std=1e-2)
        if mode == "taugate"
        else ModeCodeHP(gamma_init_std=1e-2)
    )
    ctrl = TauGateController(base, hp, mode=mode, device=device)
    ctrl.attach()
    batch = tok(PROMPTS, return_tensors="pt", padding=True).to(device)
    ctrl.calibrate([batch["input_ids"]])
    if mode == "modecode":
        with torch.no_grad():
            ctrl.params.c.add_(0.01)  # make the code non-trivial
    return ctrl


class _BatchedModes:
    """Per-row (per-user) tau/gamma applied in a single forward via broadcasting.

    Holds, per hooked layer, tau_raw/gamma_raw of shape [K, intermediate]. The
    forward_pre_hook reshapes them to [K, 1, intermediate] so each row in the
    batch (= one user) gets its own gate while sharing one forward pass.
    """

    def __init__(self, base, layer_idxs, K, inter, s, alpha, device):
        self.base = base
        self.layer_idxs = layer_idxs
        self.s = s
        self.alpha = alpha
        g = torch.Generator(device="cpu").manual_seed(0)
        self.tau = {li: torch.zeros(K, inter, device=device) for li in layer_idxs}
        self.gamma = {
            li: (torch.randn(K, inter, generator=g) * 1e-2).to(device)
            for li in layer_idxs
        }
        self._handles = []

    def _hook(self, li):
        def h(module, args):
            x = args[0]
            tau = self.tau[li].unsqueeze(1)
            gam = self.gamma[li].unsqueeze(1)
            return (taugate_apply(x, tau, gam, s=self.s, alpha=self.alpha),)

        return h

    def attach(self):
        for li in self.layer_idxs:
            mod = self.base.model.layers[li].mlp.down_proj
            self._handles.append(mod.register_forward_pre_hook(self._hook(li)))
        return self

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


@torch.no_grad()
def _bench_multitenant(base, tok, device, K: int, n_tokens: int) -> Dict:
    """TauGate: K users in ONE batched forward.  LoRA-merged: K sequential
    single-user forwards (cannot batch distinct merged weights)."""
    from steer.common.config import layer_indices

    inter = base.config.intermediate_size
    L = len(base.model.layers)
    idxs = layer_indices(L, "last25")
    prompts_k = [PROMPTS[i % len(PROMPTS)] for i in range(K)]

    bm = _BatchedModes(base, idxs, K, inter, s=3.0, alpha=0.1, device=device).attach()
    enc = tok(prompts_k, return_tensors="pt", padding=True).to(device)
    # warmup
    base.generate(
        **enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    em.reset_peak_mem(device)
    t0 = time.time()
    out = base.generate(
        **enc, max_new_tokens=n_tokens, do_sample=False, pad_token_id=tok.pad_token_id
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    dt_batched = time.time() - t0
    gen = out.shape[1] - enc["input_ids"].shape[1]
    batched_peak = em.peak_mem_bytes(device)
    bm.remove()
    tau_tok_per_s = (K * gen) / dt_batched if dt_batched > 0 else 0.0

    # merged-LoRA: serve users one at a time (cannot batch distinct merged weights)
    total_seq_wall = 0.0
    total_seq_tokens = 0
    for i in range(K):
        enc1 = tok(prompts_k[i], return_tensors="pt").to(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t0 = time.time()
        o = base.generate(
            **enc1,
            max_new_tokens=n_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        total_seq_wall += time.time() - t0
        total_seq_tokens += o.shape[1] - enc1["input_ids"].shape[1]
    # real serving throughput = total tokens / total wall (runs are serialized)
    lora_tok_per_s = total_seq_tokens / total_seq_wall if total_seq_wall > 0 else 0.0

    return {
        "K": K,
        "taugate_batched_users_per_forward": K,
        "taugate_aggregate_tok_per_s": tau_tok_per_s,
        "taugate_wall_seconds": dt_batched,
        "taugate_batched_peak_mem_bytes": batched_peak,
        "merged_lora_aggregate_tok_per_s": lora_tok_per_s,
        "merged_lora_wall_seconds": total_seq_wall,
        "merged_lora_users_per_forward": 1,
        "speedup_batched_vs_sequential": (
            (dt_batched and total_seq_wall / dt_batched) or float("nan")
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRIMARY_MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-tokens", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--multitenant-k", type=int, default=16)
    args = ap.parse_args()

    ensure_dirs()
    spec = MODELS[args.model]
    train = TrainHP()
    results: Dict = {"model": args.model, "n_tokens": args.n_tokens, "methods": {}}

    base, tok = load_frozen_model(spec, device=args.device)

    logger.info("bench: base")
    results["methods"]["base"] = _bench_single(
        base, tok, args.device, args.n_tokens, args.repeats
    )

    for mode, name in (("taugate", "taugate_ttl"), ("modecode", "modecode_ttl")):
        logger.info(f"bench: {name}")
        ctrl = _attach_controller(base, tok, args.device, mode)
        results["methods"][name] = _bench_single(
            base, tok, args.device, args.n_tokens, args.repeats
        )
        ctrl.remove()

    logger.info("bench: multitenant (TauGate batched vs merged-LoRA sequential)")
    results["multitenant"] = _bench_multitenant(
        base, tok, args.device, args.multitenant_k, args.n_tokens
    )

    logger.info("bench: ia3_ttl")
    ia3 = make_ia3_model(base, train)
    results["methods"]["ia3_ttl"] = _bench_single(
        ia3, tok, args.device, args.n_tokens, args.repeats
    )
    base = ia3.unload()

    logger.info("bench: lora_unmerged")
    lora = make_lora_model(base, train)
    results["methods"]["lora_unmerged"] = _bench_single(
        lora, tok, args.device, args.n_tokens, args.repeats
    )
    logger.info("bench: lora_merged")
    merged = lora.merge_and_unload()
    results["methods"]["lora_merged"] = _bench_single(
        merged, tok, args.device, args.n_tokens, args.repeats
    )

    out_path = os.path.join(RESULTS_DIR, "inference_bench.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"wrote {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
