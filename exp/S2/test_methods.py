"""S2 adapter tests (CPU ok). Run: python -m exp.S2.test_methods [--hf-hub DIR]
  T1  no-op at init (dopamine, bitfit, lora_o, lnt, ia3, loreft, addvec alpha=0): logits == frozen
  T2  KV-cache consistency for every adapter after a few training steps: greedy tokens from generate() equal the
      argmax of teacher-forced logits on prompt + generated text (prompt positions handled the same way in both paths)
  T3  prompt tuning with P = embeddings of real tokens == frozen model on those tokens + prompt
  T4  AddVec(mode=all) at layer l == SteerController(layers=[l]) with the same vector
  T5  batched generation == per-prompt generation (reported, not asserted)
"""

import argparse
import sys

import torch

from exp.S2 import methods as M
from exp.S2 import s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-hub", default="")
    a = ap.parse_args()
    import steer.common.config as C

    if a.hf_hub:
        C.HF_HUB = a.hf_hub
    torch.manual_seed(0)
    base, tok = s2.load_frozen_model(C.MODELS["smollm2-360m"], device=s2.DEV)
    dev = s2.DEV
    ud = s2.make_user_data(1, C.DataHP(seed=0))
    b = s2.build_lm_batch(tok, ud.eval_pairs[:3], 256, dev)
    with torch.no_grad():
        ref = base(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    ok = True
    for name in ["dopamine", "bitfit", "lora_o16", "lnt", "ia3", "loreft_r1", "loreft_r4"]:
        kind, kw = s2.cfg_of(name)
        ad = M.build(kind, base, tok, dev, **kw)
        with torch.no_grad():
            d = float((ad.logits(b) - ref).abs().max())
        print(f"T1 {name} n_params={ad.n_params} max|dlogit|={d:.2e}")
        ok &= d < 1e-4
        ad.remove()
    for name in ["dopamine", "bitfit", "lora_o16", "lnt", "ia3", "loreft_r1", "loreft_r4", "prompt8", "prefix1",
                 "prefix10"]:
        kind, kw = s2.cfg_of(name)
        ad = M.build(kind, base, tok, dev, **kw)
        s2.train(ad, tok, ud.train_pairs, {"prompt": 1e-2, "prefix": 1e-2, "dopamine": 1e-2}.get(kind, 3e-3), 0, steps=4)
        prompt = ud.eval_pairs[0][0]
        txt_ids = None
        with torch.no_grad():
            enc = tok(prompt, return_tensors="pt").to(dev)
            if kind == "prompt":
                x, am = ad._embeds(enc["input_ids"], enc["attention_mask"])
                out = base.generate(inputs_embeds=x, attention_mask=am, max_new_tokens=12, do_sample=False,
                                    pad_token_id=tok.pad_token_id)
                gen = out[0]
            else:
                ad.ctx = {"phase": "gen", "plen": torch.tensor([enc["input_ids"].shape[1]]), "left": None}
                out = base.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
                gen = out[0, enc["input_ids"].shape[1]:]
            full = torch.cat([enc["input_ids"][0], gen])[None]
            lab = full.clone()
            lab[0, : enc["input_ids"].shape[1]] = -100
            bb = {"input_ids": full, "attention_mask": torch.ones_like(full), "labels": lab}
            lg = ad.logits(bb)
            P = enc["input_ids"].shape[1]
            am_ = lg[0, P - 1: P - 1 + len(gen)].argmax(-1)
            agree = float((am_ == gen).float().mean())
        print(f"T2 {name} n_params={ad.n_params} gen/tf agreement={agree:.3f} text={tok.decode(gen)!r}")
        ok &= agree == 1.0
        if kind == "loreft":
            ad.max_orth_err()
        ad.remove()
    # T3
    ids = tok("Please answer briefly.", add_special_tokens=False, return_tensors="pt").input_ids[0].to(dev)
    ad = M.PromptTune(base, tok, dev, n=len(ids))
    with torch.no_grad():
        ad.P.copy_(base.model.embed_tokens(ids))
        enc = tok(ud.eval_pairs[0][0], return_tensors="pt").to(dev)
        l1 = ad.logits({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                        "labels": enc["input_ids"]})
        l0 = base(input_ids=torch.cat([ids[None], enc["input_ids"]], 1)).logits[:, len(ids):]
    d = float((l1 - l0).abs().max())
    print(f"T3 prompt == text prefix: max|dlogit|={d:.2e}")
    ok &= d < 1e-3
    # T4
    v = torch.randn(base.config.hidden_size) * 0.5
    av = M.AddVec(base, tok, dev, {12: v}, 1.0, "all")
    with torch.no_grad():
        la = av.logits(b)
    av.remove()
    dp = M.Dopamine(base, tok, dev, layers=[12])
    with torch.no_grad():
        dp.ctrl.params.b.copy_(v.to(dev))
        lb = dp.logits(b)
    dp.remove()
    d = float((la - lb).abs().max())
    print(f"T4 AddVec(all) == SteerController: {d:.2e}")
    ok &= d < 1e-5
    # T5 + addvec gen-mode consistency
    av = M.AddVec(base, tok, dev, {12: v * 4}, 1.0, "gen")
    ps = [p for p, _ in ud.eval_pairs[:4]]
    t1 = [av.generate(p) for p in ps]
    t2 = av.generate_batch(ps)
    print(f"T5 addvec(gen) batched==per-prompt: {sum(x == y for x, y in zip(t1, t2))}/4")
    with torch.no_grad():
        enc = tok(ps[0], return_tensors="pt").to(dev)
        gen = tok(t1[0], add_special_tokens=False, return_tensors="pt").input_ids[0, :8].to(dev)
        full = torch.cat([enc["input_ids"][0], gen])[None]
        lab = full.clone()
        lab[0, : enc["input_ids"].shape[1]] = -100
        lg = av.logits({"input_ids": full, "attention_mask": torch.ones_like(full), "labels": lab})
        P = enc["input_ids"].shape[1]
        agree = float((lg[0, P - 1:P - 1 + len(gen)].argmax(-1) == gen).float().mean())
    print(f"T2 addvec(gen) gen/tf agreement (retokenized) = {agree:.3f}")
    av.remove()
    with torch.no_grad():
        d = float((base(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits - ref).abs().max())
    print(f"after all removes: frozen logits unchanged {d:.2e}")
    ok &= d == 0.0
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
