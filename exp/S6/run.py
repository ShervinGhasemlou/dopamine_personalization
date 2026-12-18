"""S6 driver: LongLaMP per-user personalization (OPPU-style: adapt on each test user's profile, answer the user's query).

python -m exp.S6.run --model qwen2.5-1.5b-instruct --task product_review --method dopamine --shard 0 --nshards 2
Methods: frozen, bm25_1, bm25_4, dopamine, dopamine_bm25_4, lora8, pt28, svneg (StyleVector negatives), svvec (StyleVector
vectors, all layers), sv (StyleVector generation; --sv-layer --sv-alpha). Output: JSONL {uid, pred, ...} per shard, resumable.
Fixed protocol (Section 5.3 of the paper): 60 Adam steps, batch 4, grad clip 1.0; Dopamine lr 1e-2 zero-init vector added
to every layer's MLP output; LoRA r8 alpha 16 lr 5e-4 on q,k,v,o,gate,up,down; prompt tuning 28 virtual tokens (= L*d params,
exactly Dopamine's size on both Qwen2.5 backbones) lr 1e-2, init from random vocabulary embeddings. Greedy decoding.
"""
from __future__ import annotations
import argparse, glob, json, math, os, random, time

import torch

from exp.S6 import data as D

MODELS = {"qwen2.5-1.5b-instruct": "Qwen--Qwen2.5-1.5B-Instruct", "qwen2.5-7b-instruct": "Qwen--Qwen2.5-7B-Instruct"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_NEW = 512
TGT_MAX = 512


def load_model(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = sorted(glob.glob(os.path.join(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")), f"models--{MODELS[name]}", "snapshots", "*")))[0]
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok, path


def chat(tok, user_msg):
    return tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)


def with_context(query, items):
    if not items:
        return query
    ctx = "\n\n".join(f"[{i + 1}] {it['ctx']}" for i, it in enumerate(items))
    return f"Here are previous texts written by this user:\n{ctx}\n\nWrite in the same style as this user.\n{query}"


# ---------------- hooks ----------------
class AddHook:
    """Adds V[b, l] to the output of module l. V: [B, L, d] (row-wise users) or [L, d] (one user)."""

    def __init__(self, modules, decode_only=False):
        self.V = None
        self.decode_only = decode_only
        self.hs = [m.register_forward_hook(self._mk(i)) for i, m in enumerate(modules)]

    def _mk(self, i):
        def f(mod, inp, out):
            if self.V is None:
                return None
            t = out[0] if isinstance(out, tuple) else out
            if self.decode_only and t.shape[1] != 1:
                return None
            v = self.V[:, i] if self.V.dim() == 3 else self.V[i]
            v = v.to(t.dtype)
            t = t + (v[:, None, :] if v.dim() == 2 else v)
            return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return f


# ---------------- training ----------------
def build_batch(tok, items, prompt_fn=lambda it: it["x"]):
    ids, labs = [], []
    for it in items:
        p = tok(chat(tok, prompt_fn(it)), add_special_tokens=False)["input_ids"][-1024:]
        y = tok(it["y"], add_special_tokens=False)["input_ids"][:TGT_MAX] + tok("<|im_end|>", add_special_tokens=False)["input_ids"]
        ids.append(p + y); labs.append([-100] * len(p) + y)
    L = max(map(len, ids))
    pad = tok.pad_token_id
    I = torch.tensor([[pad] * (L - len(a)) + a for a in ids]).cuda()
    Y = torch.tensor([[-100] * (L - len(a)) + a for a in labs]).cuda()
    A = torch.tensor([[0] * (L - len(a)) + [1] * len(a) for a in ids]).cuda()
    return I, A, Y


def train_params(model, tok, params, user, lr, seed, steps=60, bs=4, prompt_fn=lambda it: it["x"]):
    opt = torch.optim.Adam(params, lr=lr)
    losses = []
    for batch in D.train_stream(user["profile"], steps, bs, seed, user["uid"]):
        I, A, Y = build_batch(tok, batch, prompt_fn)
        out = model(input_ids=I, attention_mask=A)
        logits = out.logits[:, -I.shape[1]:][:, :-1].float()  # prompt tuning prepends virtual positions
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), Y[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss))
    return losses


@torch.no_grad()
def generate(model, tok, prompts, bs=16, max_new=MAX_NEW, pre=None):
    outs = []
    for i in range(0, len(prompts), bs):
        chunk = [chat(tok, p) for p in prompts[i:i + bs]]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        if pre is not None:
            pre(i, i + len(chunk))
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                           temperature=None, top_p=None, top_k=None)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def bm25_top(user, k):
    from rank_bm25 import BM25Okapi
    docs = [(it["x"] + " " + it["y"]).lower().split() for it in user["profile"]]
    bm = BM25Okapi(docs)
    sc = bm.get_scores(user["query"].lower().split())
    order = sorted(range(len(docs)), key=lambda i: -sc[i])[:k]
    return [user["profile"][i] for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default="product_review")
    ap.add_argument("--method", required=True)
    ap.add_argument("--users", default="test", choices=["test", "val", "both"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sv-layer", type=int, default=-1)
    ap.add_argument("--sv-alpha", type=float, default=1.0)
    ap.add_argument("--sv-nneg", type=int, default=32)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--vec-src", default="dopamine_r")
    ap.add_argument("--root", default="runs/S6")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed)
    test, val = D.split(a.task)
    users = {"test": test, "val": val, "both": test + val}[a.users]
    users = [u for j, u in enumerate(users) if j % a.nshards == a.shard]
    name = a.method + (a.tag or (f"_L{a.sv_layer}_a{a.sv_alpha}" if a.method == "sv" else ""))
    od = f"{a.root}/{a.model}/{a.task}/{name}"
    os.makedirs(od, exist_ok=True)
    fn = f"{od}/{a.users}_shard{a.shard}of{a.nshards}.jsonl"
    done = set()
    if os.path.exists(fn):
        done = {json.loads(l)["uid"] for l in open(fn)}
    users = [u for u in users if u["uid"] not in done]
    print(f"{name}: {len(users)} users to do -> {fn}", flush=True)
    if not users:
        return
    model, tok, path = load_model(a.model)
    layers = model.model.layers
    nL, d = len(layers), model.config.hidden_size
    f = open(fn, "a")

    def emit(u, pred, **kw):
        f.write(json.dumps({"uid": u["uid"], "pred": pred, "n_profile": len(u["profile"]), **kw}) + "\n"); f.flush()

    t0 = time.time()
    if a.method in ("frozen", "bm25_1", "bm25_4"):
        k = {"frozen": 0, "bm25_1": 1, "bm25_4": 4}[a.method]
        prompts = [with_context(u["query"], bm25_top(u, k) if k else []) for u in users]
        preds = generate(model, tok, prompts, a.bs)
        for u, p in zip(users, preds):
            emit(u, p)
    elif a.method in ("dopamine", "dopamine_bm25_4"):
        hook = AddHook([l.mlp for l in layers])
        vecs, logs = [], []
        for u in users:
            vf = f"{od}/vecs/{u['uid']}.pt"
            if os.path.exists(vf):  # resume after a crash in the generation phase (same seed -> same vector)
                vecs.append(torch.load(vf).cuda()); logs.append([float("nan")]); continue
            v = torch.zeros(nL, d, device="cuda", dtype=torch.float32, requires_grad=True)
            hook.V = v
            ls = train_params(model, tok, [v], u, 1e-2, a.seed)
            vecs.append(v.detach()); logs.append(ls)
            os.makedirs(f"{od}/vecs", exist_ok=True); torch.save(v.detach().cpu(), f"{od}/vecs/{u['uid']}.pt")
            print(f"  {u['uid']} loss {ls[0]:.3f}->{sum(ls[-5:]) / 5:.3f} norm {v.norm():.2f} t={time.time() - t0:.0f}s", flush=True)
        k = 4 if a.method == "dopamine_bm25_4" else 0
        prompts = [with_context(u["query"], bm25_top(u, k) if k else []) for u in users]
        V = torch.stack(vecs)

        def pre(i, j):
            hook.V = V[i:j]
        preds = generate(model, tok, prompts, a.bs, pre=pre)  # mixed-user batches, one vector per row
        for u, p, ls, v in zip(users, preds, logs, vecs):
            emit(u, p, loss0=ls[0], loss_end=sum(ls[-5:]) / 5, vec_norm=float(v.norm()))
    elif a.method in ("dop_derange", "dop_pooled"):
        # Controls for user specificity. derange: test user j answered with the Dopamine vector of test user j+1 (fixed
        # cyclic derangement over all 100 test users in profile-length order). pooled: ONE vector trained with the same
        # budget (60 steps x 4) on profile items of the 30 validation users (disjoint from test users), used for everyone.
        hook = AddHook([l.mlp for l in layers])
        if a.method == "dop_derange":
            vd = f"{a.root}/{a.model}/{a.task}/{a.vec_src}/vecs"
            order = [u["uid"] for u in test]
            nxt = {order[j]: order[(j + 1) % len(order)] for j in range(len(order))}
            V = torch.stack([torch.load(f"{vd}/{nxt[u['uid']]}.pt") for u in users]).cuda()
        else:
            pool = {"uid": "pooled_val", "profile": [it for vu in val for it in vu["profile"]]}
            v = torch.zeros(nL, d, device="cuda", dtype=torch.float32, requires_grad=True)
            hook.V = v
            ls = train_params(model, tok, [v], pool, 1e-2, a.seed)
            print(f"  pooled loss {ls[0]:.3f}->{sum(ls[-5:]) / 5:.3f} norm {v.norm():.2f}", flush=True)
            V = v.detach()[None].expand(len(users), -1, -1).contiguous()

        def pre(i, j):
            hook.V = V[i:j]
        preds = generate(model, tok, [u["query"] for u in users], a.bs, pre=pre)
        for u, p in zip(users, preds):
            emit(u, p)
    elif a.method == "len_prompt":
        # Non-learned length control: frozen model told the user's median profile review length (words).
        import statistics
        prompts = [u["query"] + f" Write about {int(statistics.median(len(it['y'].split()) for it in u['profile']))} words."
                   for u in users]
        preds = generate(model, tok, prompts, a.bs)
        for u, p in zip(users, preds):
            emit(u, p)
    elif a.method in ("lora8", "pt28"):
        from peft import LoraConfig, PromptTuningConfig, TaskType, get_peft_model
        if a.method == "lora8":
            pm = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=LORA_TARGETS,
                                                 task_type=TaskType.CAUSAL_LM))
            lr = 5e-4
        else:
            pm = get_peft_model(model, PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=28))
            lr = 1e-2
        emb = model.get_input_embeddings().weight
        for u in users:
            useed = abs(hash((a.seed, u["uid"]))) % (2 ** 31)  # PYTHONHASHSEED=0 -> deterministic
            torch.manual_seed(useed)
            g = torch.Generator().manual_seed(useed)
            if a.method == "lora8":
                for mod in pm.modules():
                    if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                        torch.nn.init.kaiming_uniform_(mod.lora_A["default"].weight, a=math.sqrt(5))
                        torch.nn.init.zeros_(mod.lora_B["default"].weight)
            else:
                idx = torch.randint(1000, 20000, (28,), generator=g)
                with torch.no_grad():
                    pm.prompt_encoder["default"].embedding.weight.copy_(emb[idx.cuda()].float())
            params = [p for p in pm.parameters() if p.requires_grad]
            pm.train()
            ls = train_params(pm, tok, params, u, lr, a.seed)
            pm.eval()
            pred = generate(pm, tok, [u["query"]], 1)[0]
            print(f"  {u['uid']} loss {ls[0]:.3f}->{sum(ls[-5:]) / 5:.3f} t={time.time() - t0:.0f}s", flush=True)
            emit(u, pred, loss0=ls[0], loss_end=sum(ls[-5:]) / 5)
    elif a.method == "svneg":
        # StyleVector negatives: the frozen backbone's own response to each of the first sv-nneg profile inputs.
        for u in users:
            items = u["profile"][:a.sv_nneg]
            negs = generate(model, tok, [it["x"] for it in items], 32, max_new=384)
            emit(u, None, negs=negs)
    elif a.method == "svvec":
        negd = {}
        for g in glob.glob(f"{a.root}/{a.model}/{a.task}/svneg/both_shard*.jsonl"):
            for l in open(g):
                r = json.loads(l); negd[r["uid"]] = r["negs"]
        vd = f"{od}/vecs"; os.makedirs(vd, exist_ok=True)
        for u in users:
            items = u["profile"][:a.sv_nneg]
            negs = negd[u["uid"]]
            diffs = []
            with torch.no_grad():
                for it, yn in zip(items, negs):
                    hs = []
                    for y in (it["y"], yn):
                        s = chat(tok, it["x"]) + y
                        ids = tok(s, return_tensors="pt", add_special_tokens=False)["input_ids"][:, -1536:].cuda()
                        o = model(input_ids=ids, output_hidden_states=True)
                        hs.append(torch.stack([h[0, -1].float() for h in o.hidden_states[1:]]))  # [L, d] block outputs
                    diffs.append(hs[0] - hs[1])
            s = torch.stack(diffs).mean(0)
            torch.save(s.cpu(), f"{vd}/{u['uid']}.pt")
            emit(u, None, n_pairs=len(diffs), norms=[float(x) for x in s.norm(dim=1)])
    elif a.method == "sv":
        vd = f"{a.root}/{a.model}/{a.task}/svvec/vecs"
        hook = AddHook([layers[a.sv_layer]], decode_only=True)
        V = torch.stack([torch.load(f"{vd}/{u['uid']}.pt")[a.sv_layer] for u in users]).cuda() * a.sv_alpha

        def pre(i, j):
            hook.V = V[i:j][:, None, :]
        preds = generate(model, tok, [u["query"] for u in users], a.bs, pre=pre)
        for u, p in zip(users, preds):
            emit(u, p)
    else:
        raise SystemExit(f"unknown method {a.method}")
    print(f"DONE {name} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
