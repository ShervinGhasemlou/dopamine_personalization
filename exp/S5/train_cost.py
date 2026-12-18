"""S5 item 1: per-user training cost (60 Adam steps, bs 4) for Dopamine, LoRA-r8, prompt tuning (32 virtual tokens).

Uses the original training loops' structure (steer.scripts.run_steer._adapt_steer / steer.baselines._peft_common.adapt_peft):
same build_lm_batch / iterate_minibatches / clip / Adam, timed with cuda synchronize. Synthetic users (seed 0).
Per method: 1 warmup user (discarded, user 99) then timed users 0..n-1. Output: one JSON line per (method, user).
  python -m exp.S5.train_cost --model smollm2-360m [--dtype bfloat16] --n-users 5 --out runs/S5/train_cost/x.jsonl
"""
import argparse, json, os, time, dataclasses
import torch
from steer.common.config import MODELS, TrainHP, DataHP, layer_indices
from steer.common.modeling import load_frozen_model
from steer.common.textbatch import build_lm_batch, iterate_minibatches
from steer.eval.edge_metrics import optimizer_state_bytes
from steer.models.steer import SteerController
from steer.baselines.lora_ttl import make_lora_model
from steer.data.synthetic_users import make_user_data
from peft import get_peft_model, PromptTuningConfig, TaskType


def loop(model, tok, params, pairs, hp, lr, seed, device):
    opt = torch.optim.Adam(params, lr=lr, weight_decay=hp.weight_decay)
    step = 0
    while step < hp.steps:
        for mb in iterate_minibatches(pairs, hp.batch_size, seed + step):
            b = build_lm_batch(tok, mb, hp.max_len, device)
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"])
            out.loss.backward()
            if hp.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, hp.grad_clip)
            opt.step()
            step += 1
            if step >= hp.steps:
                break
    return opt, float(out.loss.detach())


def run_one(method, base, tok, spec, ud, hp, device, seed=0, n_virtual=32):
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    m0 = torch.cuda.memory_allocated(device)
    t_setup = time.perf_counter()
    if method == "steer_ttl":
        ctrl = SteerController(base, layer_indices(spec.num_layers, "all"), spec.hidden_size, device=device).attach()
        model, params, lr = base, ctrl.trainable_parameters(), hp.lr
    elif method == "lora_ttl":
        model = make_lora_model(base, hp)
        params, lr = [p for p in model.parameters() if p.requires_grad], hp.lora_lr
    elif method == "prompt_ttl":
        model = get_peft_model(base, PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=n_virtual))
        params, lr = [p for p in model.parameters() if p.requires_grad], hp.lora_lr
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t_setup
    t0 = time.perf_counter()
    opt, last = loop(model, tok, params, ud.train_pairs, hp, lr, seed, device)
    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    rec = dict(method=method, user_id=ud.user_id, seed=seed, train_seconds=train_s, setup_seconds=setup_s,
               peak_mem_bytes=int(torch.cuda.max_memory_allocated(device)), mem_before_bytes=int(m0),
               peak_over_weights_bytes=int(torch.cuda.max_memory_allocated(device) - m0),
               optimizer_bytes=optimizer_state_bytes(opt), trainable_params=int(sum(p.numel() for p in params)),
               trainable_bytes=int(sum(p.numel() * p.element_size() for p in params)), final_train_loss=last)
    del opt
    if method == "steer_ttl":
        ctrl.remove(); out = base
    elif method == "lora_ttl":
        out = model.unload()
    else:
        out = model.get_base_model()
    return rec, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="")
    ap.add_argument("--n-users", type=int, default=5)
    ap.add_argument("--methods", default="steer_ttl,lora_ttl,prompt_ttl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = MODELS[a.model]
    if a.dtype:
        spec = dataclasses.replace(spec, dtype=a.dtype)
    device = "cuda"
    base, tok = load_frozen_model(spec, device)
    hp = TrainHP()
    dh = DataHP()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    meta = dict(model=a.model, dtype=spec.dtype, attn=spec.attn, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                weights_bytes=int(torch.cuda.memory_allocated(device)), hp=dataclasses.asdict(hp))
    with open(a.out, "w") as f:
        f.write(json.dumps(dict(meta=meta)) + "\n")
        for method in a.methods.split(","):
            for uid in [99] + list(range(a.n_users)):
                ud = make_user_data(uid, dh)
                rec, base = run_one(method, base, tok, spec, ud, hp, device)
                rec.update(model=a.model, dtype=spec.dtype, warmup=(uid == 99))
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
