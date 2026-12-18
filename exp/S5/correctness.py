"""S5 item 4: batched-mixed vs single-user correctness for Dopamine.

Trains Dopamine (original hyperparameters, steer_ttl loop) for users 0..K-1 (synthetic seed 0), then for each user's first
eval prompts compares (a) one batch holding K different users (left-padded, variable length, per-row vectors) vs
(b) each user alone (batch 1, no padding): max |logit diff| over all real prompt positions, and greedy 64-token
agreement. Reference: the same comparison for the frozen model (pure batching/padding numerics, no adapter).
"""
import argparse, json, os, dataclasses
import torch
from steer.common.config import MODELS, TrainHP, DataHP, layer_indices
from steer.common.modeling import load_frozen_model
from steer.data.synthetic_users import make_user_data
from steer.models.steer import SteerController
from exp.S5.train_cost import loop
from exp.S5.serve import DopaBank


@torch.no_grad()
def gen_padded(model, tok, prompts, new, dev):
    enc = [tok(p, add_special_tokens=True).input_ids for p in prompts]
    T = max(map(len, enc)); pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (T - len(e)) + e for e in enc], device=dev)
    att = torch.tensor([[0] * (T - len(e)) + [1] * len(e) for e in enc], device=dev)
    pos = (att.cumsum(-1) - 1).clamp_min(0)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True)
    first_logits = [out.logits[i, T - len(e):].float() for i, e in enumerate(enc)]
    past, nxt, toks = out.past_key_values, out.logits[:, -1].argmax(-1), []
    toks.append(nxt)
    for _ in range(new - 1):
        att = torch.cat([att, torch.ones_like(att[:, :1])], 1)
        pos = pos[:, -1:] + 1
        out = model(input_ids=nxt[:, None], attention_mask=att, position_ids=pos, past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
        toks.append(nxt)
    return first_logits, torch.stack(toks, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dtype", default="")
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = MODELS[a.model]
    if a.dtype: spec = dataclasses.replace(spec, dtype=a.dtype)
    dev = "cuda"; model, tok = load_frozen_model(spec, dev)
    tok.padding_side = "left"
    hp, dh = TrainHP(), DataHP()
    uds = [make_user_data(u, dh) for u in range(a.k)]
    L = spec.num_layers
    bank = [torch.zeros(a.k, spec.hidden_size, device=dev, dtype=next(model.parameters()).dtype) for _ in range(L)]
    for i, ud in enumerate(uds):
        ctrl = SteerController(model, layer_indices(L, "all"), spec.hidden_size, device=dev).attach()
        loop(model, tok, ctrl.trainable_parameters(), ud.train_pairs, hp, hp.lr, 0, dev)
        with torch.no_grad():
            for li in range(L): bank[li][i] = ctrl.params.bias(li).to(bank[li].dtype)
        ctrl.remove()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = []
    for cond in ("frozen", "dopamine"):
        d = DopaBank(model, bank).attach() if cond == "dopamine" else None
        for j in range(a.n_prompts):
            prompts = [ud.eval_pairs[j][0] for ud in uds]  # user i gets its own prompt j, row i uses vector i
            if d: d.set(torch.arange(a.k, device=dev))
            bl, bt = gen_padded(model, tok, prompts, 64, dev)
            for i in range(a.k):
                if d: d.set(torch.tensor([i], device=dev))
                sl, st = gen_padded(model, tok, [prompts[i]], 64, dev)
                diff = (bl[i] - sl[0]).abs().max().item()
                agree = (bt[i] == st[0]).float()
                first_div = int((agree == 0).nonzero()[0]) if (agree == 0).any() else 64
                res.append(dict(model=a.model, dtype=spec.dtype, cond=cond, user_id=i, prompt=j, K=a.k,
                                max_abs_logit_diff=diff, logit_absmax=bl[i].abs().max().item(),
                                token_agree_frac=agree.mean().item(), first_divergence=first_div,
                                argmax_agree_prefill=(bl[i].argmax(-1) == sl[0].argmax(-1)).float().mean().item()))
                print(json.dumps(res[-1]), flush=True)
        if d: d.remove()
    with open(a.out, "w") as f:
        for r in res: f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
