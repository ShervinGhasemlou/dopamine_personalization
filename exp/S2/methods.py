"""S2 baselines: per-user adapters on a frozen decoder-only backbone (Llama-style blocks: SmolLM2, Qwen2.5, Llama).

Every adapter exposes the same interface so training and evaluation are identical across methods:
  params()                    trainable tensors (empty for training-free methods)
  n_params                    trainable parameters per user (closed-form count, see each class)
  logits(batch)               teacher-forced logits aligned with batch["input_ids"] (build_lm_batch layout)
  loss(batch)                 mean CE over target tokens (labels != -100), HF shift convention (= Dopamine's loss)
  generate(prompt)            greedy, num_beams 1, 64 new tokens, batch 1, same tokenization as steer's generate()
  generate_batch(prompts)     left-padded batched greedy (validation grids only)
  disabled()                  context manager: frozen model
  remove()                    detach hooks / restore the model

Methods (all zero-init no-ops unless stated):
  dopamine     SteerController (the original code): one additive vector per layer at mlp.down_proj output, all positions
  dop1l        Dopamine at a single layer
  bitfit       zero-init trainable bias on q,k,v,o,gate,up,down of every layer (SmolLM2 has no linear biases)
  lora_o       LoRA r on o_proj of a layer subset, peft-style init (A kaiming-uniform a=sqrt(5), B=0), scale alpha/r
  lnt          LN-tuning: per-channel gain (1 + g), g zero-init, on input/post-attention RMSNorm outputs + final norm
  ia3          (IA)^3: multiplicative (ones-init) vectors on k_proj, v_proj outputs and the down_proj input
  loreft       LoReFT (Wu et al. 2024): h + R^T (W h + b - R h) on decoder-layer outputs at the first p and last s PROMPT
               positions, prefill only; R orthonormal rows (torch orthogonal parametrization); init W = R, b = 0 (no-op)
  prompt       prompt tuning: n soft tokens prepended to the input embeddings; init = embeddings of n token ids drawn
               from ids 0..4999 with a fixed generator (seed 0); NOT a no-op at init (as in Lester et al.)
  prefix       prefix tuning (P-tuning v2 style, no reparametrization): n trainable key/value vectors per layer and kv
               head prepended inside attention; init = the frozen model's own keys/values of the first n tokens of a
               fixed neutral string (so the prefix starts in-distribution); NOT a no-op at init
  addvec       fixed (training-free) additive vectors at down_proj outputs of chosen layers, position mode
               "all" | "gen" (StyleVector Eq. 11 under the 1-indexed reading t >= |x|: last prompt token + generated)
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from steer.models.steer import SteerController

MAX_NEW = 64


def lm_loss(logits, labels):
    lg = logits[:, :-1, :]
    lb = labels[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), lb.reshape(-1), ignore_index=-100)


def prompt_lens(labels):
    """index of the first target token per row (= prompt length)."""
    t = (labels != -100).int()
    return t.argmax(dim=1)


class Adapter:
    name = "base"
    n_params = 0

    def __init__(self, model, tok, device):
        self.model, self.tok, self.dev = model, tok, device
        self._handles = []
        self.enabled = True
        self.ctx: Dict = {}

    # ---- interface
    def params(self) -> List[torch.Tensor]:
        return []

    @contextmanager
    def disabled(self):
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _set_ctx_batch(self, batch):
        self.ctx = {"phase": "tf", "plen": prompt_lens(batch["labels"])}

    def logits(self, batch):
        self._set_ctx_batch(batch)
        return self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits

    def loss(self, batch):
        return lm_loss(self.logits(batch), batch["labels"])

    @torch.no_grad()
    def generate(self, prompt: str, max_new: int = MAX_NEW) -> str:
        enc = self.tok(prompt, return_tensors="pt").to(self.dev)
        self.ctx = {"phase": "gen", "plen": torch.tensor([enc["input_ids"].shape[1]], device=self.dev), "left": None}
        out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1,
                                  pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def generate_batch(self, prompts: Sequence[str], bs: int = 16) -> List[str]:
        res = []
        old = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            for i in range(0, len(prompts), bs):
                enc = self.tok(list(prompts[i:i + bs]), return_tensors="pt", padding=True).to(self.dev)
                am = enc["attention_mask"]
                self.ctx = {"phase": "gen", "plen": am.sum(1), "left": (am == 0).sum(1)}
                out = self.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, num_beams=1,
                                          pad_token_id=self.tok.pad_token_id)
                res += [self.tok.decode(r, skip_special_tokens=True) for r in out[:, enc["input_ids"].shape[1]:]]
        finally:
            self.tok.padding_side = old
        return res


def _layers(model):
    return model.model.layers


# ------------------------------------------------------------------------------------------------ Dopamine
class Dopamine(Adapter):
    name = "dopamine"

    def __init__(self, model, tok, device, layers: Optional[List[int]] = None):
        super().__init__(model, tok, device)
        L = len(_layers(model))
        self.layer_idx = list(range(L)) if layers is None else list(layers)
        self.ctrl = SteerController(model, self.layer_idx, model.config.hidden_size, device=device)
        self.ctrl.attach()
        self.n_params = self.ctrl.num_trainable()

    def params(self):
        return self.ctrl.trainable_parameters()

    @contextmanager
    def disabled(self):
        with self.ctrl.disabled():
            yield

    def remove(self):
        self.ctrl.remove()


# ------------------------------------------------------------------------------------------------ BitFit
class BitFit(Adapter):
    name = "bitfit"
    TARGETS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
               "mlp.up_proj", "mlp.down_proj"]

    def __init__(self, model, tok, device):
        super().__init__(model, tok, device)
        self.b = []
        for layer in _layers(model):
            for t in self.TARGETS:
                m = layer.get_submodule(t)
                p = torch.zeros(m.out_features, device=device, requires_grad=True)
                self.b.append(p)
                self._handles.append(m.register_forward_hook(self._hook(p)))
        self.n_params = sum(p.numel() for p in self.b)

    def _hook(self, p):
        def h(mod, args, out):
            return out + p.to(out.dtype) if self.enabled else None
        return h

    def params(self):
        return self.b


# ------------------------------------------------------------------------------------------------ LoRA on o_proj
class LoRAO(Adapter):
    name = "lora_o"

    def __init__(self, model, tok, device, r: int = 1, layers: Optional[List[int]] = None, module: str = "self_attn.o_proj"):
        super().__init__(model, tok, device)
        L = len(_layers(model))
        self.layer_idx = list(range(0, L, 2)) if layers is None else list(layers)
        self.scale = 2.0 * r / r  # alpha = 2r (paper protocol), scale alpha / r = 2
        self.P = []
        for li in self.layer_idx:
            m = _layers(model)[li].get_submodule(module)
            A = torch.empty(r, m.in_features, device=device)
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            A.requires_grad_(True)
            B = torch.zeros(m.out_features, r, device=device, requires_grad=True)
            self.P += [A, B]
            self._handles.append(m.register_forward_hook(self._hook(A, B)))
        self.n_params = sum(p.numel() for p in self.P)

    def _hook(self, A, B):
        def h(mod, args, out):
            if not self.enabled:
                return None
            x = args[0]
            return out + self.scale * ((x @ A.t().to(x.dtype)) @ B.t().to(x.dtype))
        return h

    def params(self):
        return self.P


# ------------------------------------------------------------------------------------------------ LN-tuning
class LNTune(Adapter):
    name = "lnt"

    def __init__(self, model, tok, device):
        super().__init__(model, tok, device)
        mods = []
        for layer in _layers(model):
            mods += [layer.input_layernorm, layer.post_attention_layernorm]
        mods.append(model.model.norm)
        self.g = []
        for m in mods:
            p = torch.zeros(m.weight.shape[0], device=device, requires_grad=True)
            self.g.append(p)
            self._handles.append(m.register_forward_hook(self._hook(p)))
        self.n_params = sum(p.numel() for p in self.g)

    def _hook(self, p):
        def h(mod, args, out):
            return out * (1.0 + p.to(out.dtype)) if self.enabled else None
        return h

    def params(self):
        return self.g


# ------------------------------------------------------------------------------------------------ (IA)^3
class IA3(Adapter):
    name = "ia3"

    def __init__(self, model, tok, device):
        super().__init__(model, tok, device)
        self.v = []
        for layer in _layers(model):
            for m in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                p = torch.ones(m.out_features, device=device, requires_grad=True)
                self.v.append(p)
                self._handles.append(m.register_forward_hook(self._ohook(p)))
            m = layer.mlp.down_proj
            p = torch.ones(m.in_features, device=device, requires_grad=True)
            self.v.append(p)
            self._handles.append(m.register_forward_pre_hook(self._ihook(p)))
        self.n_params = sum(p.numel() for p in self.v)

    def _ohook(self, p):
        def h(mod, args, out):
            return out * p.to(out.dtype) if self.enabled else None
        return h

    def _ihook(self, p):
        def h(mod, args):
            if not self.enabled:
                return None
            return (args[0] * p.to(args[0].dtype),) + tuple(args[1:])
        return h

    def params(self):
        return self.v


# ------------------------------------------------------------------------------------------------ LoReFT
class LoReFT(Adapter):
    name = "loreft"

    def __init__(self, model, tok, device, r: int = 1, layers: Optional[List[int]] = None, p: int = 5, s: int = 5):
        super().__init__(model, tok, device)
        from torch.nn.utils import parametrizations

        d = model.config.hidden_size
        L = len(_layers(model))
        self.layer_idx = list(range(L)) if layers is None else list(layers)
        self.p, self.s = p, s
        self.R, self.W, self.b = nn.ModuleList(), [], []
        for li in self.layer_idx:
            lin = nn.Linear(d, r, bias=False).to(device)
            lin = parametrizations.orthogonal(lin)  # wide (r x d): orthonormal rows
            for q in lin.parameters():
                q.requires_grad_(True)
            self.R.append(lin)
            W = lin.weight.detach().clone().requires_grad_(True)  # W = R  -> exact no-op at init (b = 0)
            b = torch.zeros(r, device=device, requires_grad=True)
            self.W.append(W)
            self.b.append(b)
            self._handles.append(_layers(model)[li].register_forward_hook(self._hook(len(self.W) - 1)))
        self.n_params = len(self.layer_idx) * (2 * r * d + r)
        self.max_orth_err()

    def max_orth_err(self) -> float:
        e = 0.0
        with torch.no_grad():
            for lin in self.R:
                R = lin.weight
                e = max(e, float((R @ R.t() - torch.eye(R.shape[0], device=R.device)).abs().max()))
        assert e < 1e-4, f"R not orthonormal: {e}"
        return e

    def _mask(self, T, B):
        c = self.ctx
        if c.get("phase") == "gen" and T == 1:
            return None  # decode steps: no edit (prefill only)
        plen = c["plen"].to(self.dev)
        left = c.get("left")
        left = torch.zeros_like(plen) if left is None else left.to(self.dev)
        pos = torch.arange(T, device=self.dev)[None, :] - left[:, None]  # index within the real prompt
        n = plen[:, None]
        p = torch.minimum(torch.full_like(n, self.p), n // 2) if True else None
        s = torch.minimum(torch.full_like(n, self.s), (n + 1) // 2)
        p = torch.where(n >= self.p + self.s, torch.full_like(n, self.p), p)
        s = torch.where(n >= self.p + self.s, torch.full_like(n, self.s), s)
        m = ((pos >= 0) & (pos < p)) | ((pos >= n - s) & (pos < n))
        return m

    def _hook(self, i):
        def h(mod, args, out):
            if not self.enabled:
                return None
            hs = out[0] if isinstance(out, tuple) else out
            Bsz, T, _ = hs.shape
            m = self._mask(T, Bsz)
            if m is None:
                return None
            R = self.R[i].weight.to(hs.dtype)
            W = self.W[i].to(hs.dtype)
            delta = (hs @ W.t() + self.b[i].to(hs.dtype) - hs @ R.t()) @ R
            hs2 = hs + m[..., None].to(hs.dtype) * delta
            return (hs2,) + tuple(out[1:]) if isinstance(out, tuple) else hs2
        return h

    def params(self):
        return list(self.R.parameters()) + self.W + self.b


# ------------------------------------------------------------------------------------------------ prompt tuning
class PromptTune(Adapter):
    name = "prompt"

    def __init__(self, model, tok, device, n: int = 32):
        super().__init__(model, tok, device)
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(0, 5000, (n,), generator=g).to(device)
        with torch.no_grad():
            self.P = model.model.embed_tokens(ids).detach().clone().float().requires_grad_(True)
        self.n = n
        self.n_params = self.P.numel()

    def params(self):
        return [self.P]

    def _embeds(self, ids, am):
        e = self.model.model.embed_tokens(ids)
        if not self.enabled:
            return e, am
        B = ids.shape[0]
        P = self.P.to(e.dtype)[None].expand(B, -1, -1)
        return torch.cat([P, e], 1), torch.cat([torch.ones(B, self.n, dtype=am.dtype, device=am.device), am], 1)

    def logits(self, batch):
        x, am = self._embeds(batch["input_ids"], batch["attention_mask"])
        lg = self.model(inputs_embeds=x, attention_mask=am).logits
        return lg[:, self.n:] if self.enabled else lg

    @torch.no_grad()
    def generate(self, prompt, max_new: int = MAX_NEW):
        enc = self.tok(prompt, return_tensors="pt").to(self.dev)
        x, am = self._embeds(enc["input_ids"], enc["attention_mask"])
        out = self.model.generate(inputs_embeds=x, attention_mask=am, max_new_tokens=max_new, do_sample=False,
                                  num_beams=1, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0], skip_special_tokens=True)

    def generate_batch(self, prompts, bs=16):
        return [self.generate(p) for p in prompts]


# ------------------------------------------------------------------------------------------------ prefix tuning
_PREFIX = {"active": None}


def _install_prefix_patch():
    import transformers.models.llama.modeling_llama as ml
    import transformers.models.qwen2.modeling_qwen2 as mq

    for mod in (ml, mq):
        if getattr(mod, "_s2_patched", False):
            continue
        orig = mod.eager_attention_forward

        def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, _orig=orig, **kw):
            pf = _PREFIX["active"]
            if pf is not None and pf.enabled:
                li = module.layer_idx
                B = key.shape[0]
                pk = pf.K[li].to(key.dtype)[None].expand(B, -1, -1, -1)
                pv = pf.V[li].to(value.dtype)[None].expand(B, -1, -1, -1)
                key = torch.cat([pk, key], 2)
                value = torch.cat([pv, value], 2)
                if attention_mask is not None:
                    q, kv = attention_mask.shape[-2], attention_mask.shape[-1]
                    z = torch.zeros(*attention_mask.shape[:-1], pf.n, dtype=attention_mask.dtype,
                                    device=attention_mask.device)
                    attention_mask = torch.cat([z, attention_mask[..., : key.shape[-2] - pf.n]], -1)
                else:
                    assert query.shape[-2] == 1, "prefix patch needs an explicit mask for q_len > 1"
            return _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)

        mod.eager_attention_forward = patched
        mod._s2_patched = True


class PrefixTune(Adapter):
    name = "prefix"
    INIT_TEXT = "The following is a short answer written in the requested style, with all the facts included."

    def __init__(self, model, tok, device, n: int = 1):
        super().__init__(model, tok, device)
        assert model.config._attn_implementation == "eager", "prefix tuning patch needs eager attention"
        _install_prefix_patch()
        ids = tok(self.INIT_TEXT, return_tensors="pt", add_special_tokens=False).input_ids[:, :n].to(device)
        assert ids.shape[1] == n
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=True)
        cache = out.past_key_values
        L = len(_layers(model))
        self.K, self.V = [], []
        for li in range(L):
            if hasattr(cache, "layers"):
                k, v = cache.layers[li].keys, cache.layers[li].values
            else:
                k, v = cache[li]
            self.K.append(k[0].detach().clone().float().requires_grad_(True))  # (kv_heads, n, head_dim)
            self.V.append(v[0].detach().clone().float().requires_grad_(True))
        self.n = n
        self.n_params = sum(p.numel() for p in self.K + self.V)
        _PREFIX["active"] = self

    def params(self):
        return self.K + self.V

    def remove(self):
        _PREFIX["active"] = None


# ------------------------------------------------------------------------------------------------ fixed vectors
class AddVec(Adapter):
    """Training-free: add alpha * vecs[l] at layers[l].mlp.down_proj output. mode 'all' | 'gen'."""
    name = "addvec"

    def __init__(self, model, tok, device, vecs: Dict[int, torch.Tensor], alpha: float, mode: str = "gen"):
        super().__init__(model, tok, device)
        self.vecs = {l: v.to(device).float() for l, v in vecs.items()}
        self.alpha, self.mode = alpha, mode
        for l in self.vecs:
            self._handles.append(_layers(model)[l].mlp.down_proj.register_forward_hook(self._hook(l)))

    def _hook(self, l):
        def h(mod, args, out):
            if not self.enabled or self.alpha == 0:
                return None
            v = (self.alpha * self.vecs[l]).to(out.dtype)
            if self.mode == "all":
                return out + v
            T = out.shape[1]
            c = self.ctx
            if c.get("phase") == "gen":
                if T == 1:
                    return out + v
                m = torch.zeros(out.shape[0], T, 1, device=out.device, dtype=out.dtype)
                m[:, -1] = 1  # prefill: last prompt token only (left padding keeps it at -1)
                return out + m * v
            plen = c["plen"].to(out.device)
            m = (torch.arange(T, device=out.device)[None, :] >= (plen[:, None] - 1)).to(out.dtype)[..., None]
            return out + m * v
        return h


def build(name: str, model, tok, device, **kw) -> Adapter:
    if name == "none":
        return Adapter(model, tok, device)
    cls = {"dopamine": Dopamine, "bitfit": BitFit, "lora_o": LoRAO, "lnt": LNTune, "ia3": IA3, "loreft": LoReFT,
           "prompt": PromptTune, "prefix": PrefixTune}[name]
    return cls(model, tok, device, **kw)
