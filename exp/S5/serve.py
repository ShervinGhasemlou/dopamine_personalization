"""S5 item 2: mixed-user serving throughput (greedy, 64 new tokens, KV cache, K distinct users in one batch).

Methods
  frozen           backbone only (upper bound)
  dopamine         per-row additive vectors gathered from a user bank, added to mlp.down_proj output by a forward hook
  lora_bmm         LoRA-r8 unmerged on q,k,v,o,gate,up,down; per-row A/B gathered from a bank, applied with torch.bmm
                   (naive Punica-style batched kernel, our own implementation)
  lora_merged_seq  LoRA-r8 merged into the weights, one user at a time (batch 1), unmerged after; timed with and without merge
Adapter values are random (timing does not depend on values; correctness with trained vectors is in correctness.py).
Prompts: real synthetic eval prompts (users 0..K-1) concatenated/truncated to exactly --prompt-len tokens (no padding).
Decode loop is our own (prefill + 63 single-token steps, no EOS stop) so every method does identical work.
Output: JSON lines, one per (method, K, rep).
"""
import argparse, json, os, time, dataclasses
import torch, torch.nn as nn
from steer.common.config import MODELS, DataHP
from steer.common.modeling import load_frozen_model
from steer.data.synthetic_users import make_user_data
from steer.baselines._peft_common import LORA_TARGETS

U = 64


def make_prompts(tok, n, plen):
    out = []
    for u in range(n):
        ids = []
        for p, _ in make_user_data(u, DataHP()).eval_pairs:
            ids += tok(p, add_special_tokens=False).input_ids
            if len(ids) >= plen:
                break
        out.append(ids[:plen])
    return torch.tensor(out)


@torch.no_grad()
def greedy(model, ids, new=64):
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1)
    toks = [nxt]
    for _ in range(new - 1):
        out = model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
        toks.append(nxt)
    return torch.stack(toks, 1)


class DopaBank:
    """bank[l] : [U, H]; active row ids set per batch; hook adds bank[l][ids][:, None, :]."""
    def __init__(self, model, bank):
        self.model, self.bank, self.ids, self.h = model, bank, None, []
    def attach(self):
        for li, layer in enumerate(self.model.model.layers):
            self.h.append(layer.mlp.down_proj.register_forward_hook(self._hook(li)))
        return self
    def _hook(self, li):
        def f(mod, args, out):
            return out + self.cur[li][:, None, :]
        return f
    def set(self, ids):
        self.cur = [b.index_select(0, ids) for b in self.bank]  # gather once per batch, reused across decode steps
    def remove(self):
        for h in self.h: h.remove()
        self.h = []


class LoraBmm(nn.Module):
    def __init__(self, base, A, B, scale):
        super().__init__()
        self.base, self.A, self.B, self.scale, self.cA, self.cB = base, A, B, scale, None, None
    def set(self, ids):
        self.cA, self.cB = self.A.index_select(0, ids), self.B.index_select(0, ids)
    def forward(self, x):
        return self.base(x) + self.scale * torch.bmm(torch.bmm(x, self.cA), self.cB)


def lora_modules(model):
    mods = []
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for n in LORA_TARGETS:
                if hasattr(parent, n):
                    mods.append((parent, n))
    return mods


def make_lora_bank(model, r, dtype, dev, g):
    bank = []
    for parent, n in lora_modules(model):
        lin = getattr(parent, n)
        A = (torch.randn(U, lin.in_features, r, generator=g) / lin.in_features ** 0.5).to(dev, dtype)
        B = (torch.randn(U, r, lin.out_features, generator=g) * 1e-3).to(dev, dtype)
        bank.append((parent, n, A, B))
    return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="")
    ap.add_argument("--ks", default="1,2,4,8,16,32,64")
    ap.add_argument("--methods", default="frozen,dopamine,lora_bmm,lora_merged_seq")
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = MODELS[a.model]
    if a.dtype:
        spec = dataclasses.replace(spec, dtype=a.dtype)
    dev = "cuda"
    model, tok = load_frozen_model(spec, dev)
    dtype = next(model.parameters()).dtype
    H, L = spec.hidden_size, spec.num_layers
    g = torch.Generator().manual_seed(0)
    prompts = make_prompts(tok, U, a.prompt_len).to(dev)
    dbank = [(torch.randn(U, H, generator=g) * 0.05).to(dev, dtype) for _ in range(L)]
    lbank = make_lora_bank(model, a.r, dtype, dev, g)
    scale = 2.0  # alpha = 2r
    weights_bytes = torch.cuda.memory_allocated(dev)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    f = open(a.out, "w")
    f.write(json.dumps(dict(meta=dict(model=a.model, dtype=str(dtype), attn=spec.attn, gpu=torch.cuda.get_device_name(0),
                                      torch=torch.__version__, prompt_len=a.prompt_len, new_tokens=a.new,
                                      weights_plus_banks_bytes=int(weights_bytes)))) + "\n")

    def emit(rec):
        rec.update(model=a.model, dtype=str(dtype))
        f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec), flush=True)

    def timed(fn):
        torch.cuda.synchronize(); t = time.perf_counter(); r = fn(); torch.cuda.synchronize()
        return time.perf_counter() - t, r

    for method in a.methods.split(","):
        for K in [int(k) for k in a.ks.split(",")]:
            ids = torch.arange(K, device=dev)
            x = prompts[:K]
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            setup = None
            if method == "dopamine":
                d = DopaBank(model, dbank).attach()
                def run():
                    d.set(ids); return greedy(model, x, a.new)
            elif method == "lora_bmm":
                wr = []
                for parent, n, A, B in lbank:
                    m = LoraBmm(getattr(parent, n), A, B, scale); setattr(parent, n, m); wr.append((parent, n, m))
                def run():
                    for _, _, m in wr: m.set(ids)
                    return greedy(model, x, a.new)
            elif method == "frozen":
                def run():
                    return greedy(model, x, a.new)
            if method == "lora_merged_seq":
                for rep in range(a.warmup + a.reps):
                    tm = tg = 0.0
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    for u in range(K):
                        s = time.perf_counter()
                        deltas = []
                        for parent, n, A, B in lbank:
                            W = getattr(parent, n).weight
                            dW = (scale * (A[u] @ B[u])).T.to(W.dtype)
                            W.add_(dW); deltas.append((W, dW))
                        torch.cuda.synchronize(); tm += time.perf_counter() - s
                        dt, _ = timed(lambda: greedy(model, x[u:u + 1], a.new)); tg += dt
                        s = time.perf_counter()
                        for W, dW in deltas: W.sub_(dW)
                        torch.cuda.synchronize(); tm += time.perf_counter() - s
                    total = time.perf_counter() - t0
                    if rep >= a.warmup:
                        emit(dict(method=method, K=K, rep=rep - a.warmup, latency_s=total, latency_excl_merge_s=tg,
                                  merge_unmerge_s=tm, tokens_per_s=K * a.new / total, tokens_per_s_excl_merge=K * a.new / tg,
                                  peak_mem_bytes=int(torch.cuda.max_memory_allocated(dev))))
                continue
            for rep in range(a.warmup + a.reps):
                dt, toks = timed(run)
                if rep >= a.warmup:
                    emit(dict(method=method, K=K, rep=rep - a.warmup, latency_s=dt, tokens_per_s=K * a.new / dt,
                              peak_mem_bytes=int(torch.cuda.max_memory_allocated(dev)), out_tokens=int(toks.numel())))
            if method == "dopamine":
                d.remove()
            elif method == "lora_bmm":
                for parent, n, m in wr: setattr(parent, n, m.base)
    f.close()


if __name__ == "__main__":
    main()
