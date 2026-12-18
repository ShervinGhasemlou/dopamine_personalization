"""S5 item 3: vLLM multi-LoRA (Punica/SGMV kernels) serving, K distinct LoRA-r8 users per batch, 64 new tokens greedy.
Adapters: random LoRA-r8 (q,k,v,o,gate,up,down; alpha 16) saved in peft format. Same prompt construction as serve.py.
Logs every failure. Output JSON lines, one per (method, K, rep); method in {vllm_frozen, vllm_multilora}.
"""
import argparse, json, os, time, traceback
import torch


def make_adapters(model_path, out_dir, n, r=8):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    from steer.baselines._peft_common import LORA_TARGETS
    if os.path.exists(os.path.join(out_dir, f"u{n-1}", "adapter_config.json")):
        return
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    pm = get_peft_model(base, LoraConfig(r=r, lora_alpha=2 * r, target_modules=LORA_TARGETS, lora_dropout=0.0, task_type="CAUSAL_LM"))
    g = torch.Generator().manual_seed(0)
    for u in range(n):
        with torch.no_grad():
            for name, p in pm.named_parameters():
                if "lora_B" in name:
                    p.copy_(torch.randn(p.shape, generator=g) * 1e-3)
                elif "lora_A" in name:
                    p.copy_(torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5)
        pm.save_pretrained(os.path.join(out_dir, f"u{u}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ks", default="1,2,4,8,16,32,64")
    ap.add_argument("--warmup", type=int, default=2); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from steer.common.config import MODELS
    from transformers import AutoTokenizer
    from exp.S5.serve import make_prompts
    spec = MODELS[a.model]
    path = spec.path
    ad = f"data/S5_loras/{a.model}"
    make_adapters(path, ad, 64)
    tok = AutoTokenizer.from_pretrained(path)
    prompts = make_prompts(tok, 64, a.prompt_len).tolist()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.inputs import TokensPrompt
    dt = "bfloat16"  # vLLM LoRA (punica triton) kernels assert fp16/bf16; SmolLM2 therefore bf16 here (HF serve.py: fp32)
    llm = LLM(model=path, dtype=dt, enable_lora=True, max_lora_rank=8, max_loras=64, max_cpu_loras=64,
              max_num_seqs=64, gpu_memory_utilization=0.6, seed=0,
              **({'attention_config': {'backend': os.environ['S5_VLLM_ATTN']}} if os.environ.get('S5_VLLM_ATTN') else {}))
    sp = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    f = open(a.out, "w")
    f.write(json.dumps(dict(meta=dict(model=a.model, dtype=dt, vllm_dtype=dt, prompt_len=a.prompt_len))) + "\n")
    for method in ("vllm_frozen", "vllm_multilora"):
        for K in [int(k) for k in a.ks.split(",")]:
            ps = [TokensPrompt(prompt_token_ids=prompts[i]) for i in range(K)]
            lr = [LoRARequest(f"u{i}", i + 1, os.path.join(ad, f"u{i}")) for i in range(K)] if method == "vllm_multilora" else None
            for rep in range(a.warmup + a.reps):
                torch.cuda.synchronize(); t = time.perf_counter()
                outs = llm.generate(ps, sp, lora_request=lr, use_tqdm=False)
                dtm = time.perf_counter() - t
                ntok = sum(len(o.outputs[0].token_ids) for o in outs)
                if rep >= a.warmup:
                    rec = dict(method=method, K=K, rep=rep - a.warmup, latency_s=dtm, tokens_per_s=ntok / dtm, out_tokens=ntok, model=a.model, dtype=dt)
                    f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec), flush=True)
    f.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); raise
