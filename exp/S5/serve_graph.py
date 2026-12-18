"""S5 additional (not pre-registered; added after vLLM showed that the HF-eager regime is kernel-launch bound):
the same four HF methods as serve.py, but with a static KV cache and the single-token decode step captured in a CUDA graph
(prefill eager, then 63 graph replays). Removes Python/launch overhead so the per-method arithmetic and memory traffic
show. Per-user adapter rows are gathered into fixed buffers before each batch (graph-safe). Capture time excluded from
latency, reported separately. Same prompts, adapters (random), K grid, warmup/reps and output schema as serve.py.
"""
import argparse, json, os, time, dataclasses
import torch
from transformers.cache_utils import StaticCache
from steer.common.config import MODELS
from steer.common.modeling import load_frozen_model
from exp.S5.serve import greedy, make_prompts, make_lora_bank, lora_modules, U
from steer.baselines._peft_common import LORA_TARGETS


class Runner:
    def __init__(self, model, K, T, new, dev):
        self.model, self.K, self.T, self.new = model, K, T, new
        self.cache = StaticCache(config=model.config, max_cache_len=T + new)
        self.inp = torch.zeros(K, 1, dtype=torch.long, device=dev)
        self.cp = torch.tensor([T], device=dev)
        self.cpp = torch.arange(T, device=dev)
        self.g = None
        dt = next(model.parameters()).dtype
        self.minv = torch.finfo(dt).min
        self.mask = torch.full((K, 1, 1, T + new), self.minv, dtype=dt, device=dev)  # 4D additive mask, passed through as-is

    def _step(self):
        out = self.model(input_ids=self.inp, attention_mask=self.mask, past_key_values=self.cache, cache_position=self.cp, use_cache=True)
        return out.logits[:, -1].argmax(-1)

    @torch.no_grad()
    def capture(self, x):
        self.prefill(x)
        self.mask.fill_(self.minv); self.mask[..., : self.T + 1] = 0
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2): self.tok = self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.tok = self._step()

    @torch.no_grad()
    def prefill(self, x):
        out = self.model(input_ids=x, past_key_values=self.cache, cache_position=self.cpp, use_cache=True)
        return out.logits[:, -1].argmax(-1)

    @torch.no_grad()
    def run(self, x):
        nxt = self.prefill(x); toks = [nxt]
        self.mask.fill_(self.minv); self.mask[..., : self.T] = 0
        for t in range(self.new - 1):
            self.mask[..., self.T + t] = 0
            self.inp.copy_(nxt[:, None]); self.cp.fill_(self.T + t)
            self.g.replay(); nxt = self.tok.clone(); toks.append(nxt)
        return torch.stack(toks, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ks", default="1,2,4,8,16,32,64")
    ap.add_argument("--methods", default="frozen,dopamine,lora_bmm,lora_merged_seq")
    ap.add_argument("--prompt-len", type=int, default=40); ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = MODELS[a.model]; dev = "cuda"
    model, tok = load_frozen_model(spec, dev)
    dtype = next(model.parameters()).dtype; H, L = spec.hidden_size, spec.num_layers
    g = torch.Generator().manual_seed(0)
    prompts = make_prompts(tok, U, a.prompt_len).to(dev)
    dbank = [(torch.randn(U, H, generator=g) * 0.05).to(dev, dtype) for _ in range(L)]
    lbank = make_lora_bank(model, 8, dtype, dev, g); scale = 2.0
    os.makedirs(os.path.dirname(a.out), exist_ok=True); f = open(a.out, "w")
    f.write(json.dumps(dict(meta=dict(model=a.model, dtype=str(dtype), mode="static_cache+cuda_graph_decode", prompt_len=a.prompt_len))) + "\n")

    def emit(rec):
        rec.update(model=a.model, dtype=str(dtype)); f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec), flush=True)

    for method in a.methods.split(","):
        for K in [int(k) for k in a.ks.split(",")]:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            ids = torch.arange(K, device=dev); handles, swapped = [], []
            if method == "dopamine":
                bufs = [b.index_select(0, ids).clone() for b in dbank]
                for li, layer in enumerate(model.model.layers):
                    handles.append(layer.mlp.down_proj.register_forward_hook(lambda m, i, o, b=bufs[li]: o + b[:, None, :]))
                def setb(): [torch.index_select(b, 0, ids, out=buf) for b, buf in zip(dbank, bufs)]
            elif method == "lora_bmm":
                class LB(torch.nn.Module):
                    def __init__(s, base, A, B):
                        super().__init__(); s.base, s.A, s.B = base, A, B
                        s.cA, s.cB = A.index_select(0, ids).clone(), B.index_select(0, ids).clone()
                    def forward(s, x): return s.base(x) + scale * torch.bmm(torch.bmm(x, s.cA), s.cB)
                for parent, n, A, B in lbank:
                    m = LB(getattr(parent, n), A, B); setattr(parent, n, m); swapped.append((parent, n, m))
                def setb():
                    for _, _, m in swapped:
                        torch.index_select(m.A, 0, ids, out=m.cA); torch.index_select(m.B, 0, ids, out=m.cB)
            else:
                def setb(): pass
            if method == "lora_merged_seq":
                R = Runner(model, 1, a.prompt_len, a.new, dev)
                t0 = time.perf_counter(); R.capture(prompts[:1]); torch.cuda.synchronize(); cap = time.perf_counter() - t0
                for rep in range(a.warmup + a.reps):
                    tm = tg = 0.0; torch.cuda.synchronize(); t0 = time.perf_counter()
                    for u in range(K):
                        s = time.perf_counter(); deltas = []
                        for parent, n, A, B in lbank:
                            W = getattr(parent, n).weight; dW = (scale * (A[u] @ B[u])).T.to(W.dtype); W.add_(dW); deltas.append((W, dW))
                        torch.cuda.synchronize(); tm += time.perf_counter() - s
                        s = time.perf_counter(); R.run(prompts[u:u + 1]); torch.cuda.synchronize(); tg += time.perf_counter() - s
                        s = time.perf_counter()
                        for W, dW in deltas: W.sub_(dW)
                        torch.cuda.synchronize(); tm += time.perf_counter() - s
                    total = time.perf_counter() - t0
                    if rep >= a.warmup:
                        emit(dict(method=method, K=K, rep=rep - a.warmup, latency_s=total, latency_excl_merge_s=tg, merge_unmerge_s=tm,
                                  tokens_per_s=K * a.new / total, tokens_per_s_excl_merge=K * a.new / tg, capture_s=cap,
                                  peak_mem_bytes=int(torch.cuda.max_memory_allocated(dev))))
                del R; continue
            R = Runner(model, K, a.prompt_len, a.new, dev)
            setb(); t0 = time.perf_counter(); R.capture(prompts[:K]); torch.cuda.synchronize(); cap = time.perf_counter() - t0
            for rep in range(a.warmup + a.reps):
                torch.cuda.synchronize(); t = time.perf_counter(); setb(); toks = R.run(prompts[:K]); torch.cuda.synchronize(); dt = time.perf_counter() - t
                if rep >= a.warmup:
                    emit(dict(method=method, K=K, rep=rep - a.warmup, latency_s=dt, tokens_per_s=K * a.new / dt, capture_s=cap,
                              peak_mem_bytes=int(torch.cuda.max_memory_allocated(dev)), out_tokens=int(toks.numel())))
            ref = greedy(model, prompts[:K], a.new)  # eager DynamicCache path (serve.py), same hooks/buffers active
            emit(dict(method=method, K=K, check="graph_vs_eager_tokens", token_agree=float((ref == toks).float().mean()),
                      all_identical=bool((ref == toks).all())))
            del R
            for h in handles: h.remove()
            for parent, n, m in swapped: setattr(parent, n, m.base)
    f.close()


if __name__ == "__main__":
    main()
