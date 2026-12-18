"""Summaries for S5: reads runs/S5/{train_cost,serve,correctness,vllm}/*.jsonl -> results/S5/*.csv (+ printed tables).
  python -m exp.S5.summarize --runs runs/S5 --out results/S5
Training: per (model, dtype, method) medians over the 5 timed users (warmup user 99 excluded); paired differences vs Dopamine
over the same users with 95% bootstrap CI (exp.common.stats.paired_bootstrap, 10k resamples).
Serving: per (model, method, K) median over 5 timed reps; ratio to frozen; 95% CI of the difference in mean latency
vs Dopamine from an independent bootstrap over reps (reps are not paired units).
"""
import argparse, csv, glob, json, os, statistics as st
import numpy as np
from exp.common.stats import paired_bootstrap


def rows(path):
    out = []
    for f in sorted(glob.glob(path)):
        for l in open(f):
            r = json.loads(l)
            if "meta" not in r:
                r["_file"] = f; out.append(r)
    return out


def wcsv(path, recs):
    if not recs: return
    keys = list(dict.fromkeys(k for r in recs for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(recs)
    print(f"wrote {path} ({len(recs)} rows)")


def boot_ind(a, b, n=10000, seed=0):
    g = np.random.default_rng(seed); a, b = np.asarray(a), np.asarray(b)
    d = g.choice(a, (n, len(a))).mean(1) - g.choice(b, (n, len(b))).mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs/S5"); ap.add_argument("--out", default="results/S5")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    # ---------- training cost ----------
    tr = [r for r in rows(f"{a.runs}/train_cost/*.jsonl") if not r["warmup"]]
    files = {}
    for r in tr:
        files.setdefault((r["model"], r["dtype"]), set()).add(r["_file"])
    # prefer the clean rerun file when present
    def keep(r):
        fs = files[(r["model"], r["dtype"])]
        rer = [f for f in fs if "rerun" in f]
        return (r["_file"] in rer) if rer else True
    tr = [r for r in tr if keep(r)]
    summ = []
    for (m, d) in sorted({(r["model"], r["dtype"]) for r in tr}):
        by = {}
        for r in tr:
            if (r["model"], r["dtype"]) == (m, d): by.setdefault(r["method"], {})[r["user_id"]] = r
        for meth, us in by.items():
            v = list(us.values())
            rec = dict(model=m, dtype=d, method=meth, n_users=len(v), users=" ".join(map(str, sorted(us))), seed=0,
                       median_train_s=st.median(x["train_seconds"] for x in v), min_train_s=min(x["train_seconds"] for x in v),
                       max_train_s=max(x["train_seconds"] for x in v),
                       median_peak_mem_GiB=st.median(x["peak_mem_bytes"] for x in v) / 2**30,
                       max_peak_mem_GiB=max(x["peak_mem_bytes"] for x in v) / 2**30,
                       median_peak_over_weights_GiB=st.median(x["peak_over_weights_bytes"] for x in v) / 2**30,
                       optimizer_bytes=v[0]["optimizer_bytes"], trainable_params=v[0]["trainable_params"],
                       trainable_bytes=v[0]["trainable_bytes"], source=os.path.basename(v[0]["_file"]))
            if meth != "steer_ttl" and "steer_ttl" in by:
                common = sorted(set(us) & set(by["steer_ttl"]))
                for key, name in (("train_seconds", "train_s"), ("peak_mem_bytes", "peak_mem_GiB")):
                    sc = 2**30 if name.endswith("GiB") else 1
                    pb = paired_bootstrap([us[u][key] / sc for u in common], [by["steer_ttl"][u][key] / sc for u in common])
                    rec[f"diff_{name}_vs_dopamine"] = pb["diff"]; rec[f"ci95_{name}_vs_dopamine"] = "[%.4g, %.4g]" % tuple(pb["ci95"])
                rec["n_paired"] = len(common)
            summ.append(rec)
    wcsv(f"{a.out}/train_cost_summary.csv", summ)
    wcsv(f"{a.out}/train_cost_per_user.csv", [{k: v for k, v in r.items() if k != "_file"} | {"source": os.path.basename(r["_file"])} for r in tr])
    # ---------- serving ----------
    for tag, sv in (("serve_summary", rows(f"{a.runs}/serve/*.jsonl") + rows(f"{a.runs}/vllm/*.jsonl")),
                    ("serve_p512_summary", rows(f"{a.runs}/serve_p512/*.jsonl")),
                    ("serve_graph_summary", rows(f"{a.runs}/serve_graph/*.jsonl"))):
      out = []
      for m in sorted({r["model"] for r in sv}):
          cell = {}
          for r in sv:
              if r["model"] == m and "check" not in r: cell.setdefault((r["method"], r["K"]), []).append(r)
          for (meth, K), v in sorted(cell.items(), key=lambda x: (x[0][0], x[0][1])):
              lat = [x["latency_s"] for x in v]
              rec = dict(model=m, method=meth, K=K, n_reps=len(v), median_latency_s=st.median(lat),
                         median_tokens_per_s=st.median(x["tokens_per_s"] for x in v),
                         peak_mem_GiB=max(x.get("peak_mem_bytes", 0) for x in v) / 2**30 or "",
                         source=os.path.basename(v[0]["_file"]))
              if "latency_excl_merge_s" in v[0]:
                  rec["median_latency_excl_merge_s"] = st.median(x["latency_excl_merge_s"] for x in v)
                  rec["median_tokens_per_s_excl_merge"] = st.median(x["tokens_per_s_excl_merge"] for x in v)
                  rec["median_merge_unmerge_s"] = st.median(x["merge_unmerge_s"] for x in v)
              fz = cell.get(("vllm_frozen" if meth.startswith("vllm") else "frozen", K))
              if fz: rec["tokens_per_s_rel_frozen"] = rec["median_tokens_per_s"] / st.median(x["tokens_per_s"] for x in fz)
              dp = cell.get(("dopamine", K))
              if dp and meth != "dopamine":
                  rec["diff_mean_latency_vs_dopamine_s"] = float(np.mean(lat) - np.mean([x["latency_s"] for x in dp]))
                  rec["ci95_diff_latency_vs_dopamine"] = "[%.4g, %.4g]" % boot_ind(lat, [x["latency_s"] for x in dp])
              out.append(rec)
      wcsv(f"{a.out}/{tag}.csv", out)
    wcsv(f"{a.out}/serve_graph_check.csv", [{k: v for k, v in r.items() if k != "_file"} for r in rows(f"{a.runs}/serve_graph/*.jsonl") if "check" in r])
    # ---------- correctness ----------
    co = rows(f"{a.runs}/correctness/*.jsonl")
    cs = []
    for (m, c) in sorted({(r["model"], r["cond"]) for r in co}):
        v = [r for r in co if (r["model"], r["cond"]) == (m, c)]
        cs.append(dict(model=m, dtype=v[0]["dtype"], cond=c, K=v[0]["K"], n_users=len({r["user_id"] for r in v}),
                       n_user_prompt_pairs=len(v), max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in v),
                       median_max_abs_logit_diff=st.median(r["max_abs_logit_diff"] for r in v),
                       max_logit_abs=max(r["logit_absmax"] for r in v),
                       frac_pairs_all64_tokens_identical=float(np.mean([r["token_agree_frac"] == 1.0 for r in v])),
                       mean_token_agree=float(np.mean([r["token_agree_frac"] for r in v])),
                       min_first_divergence=min(r["first_divergence"] for r in v),
                       mean_prefill_argmax_agree=float(np.mean([r["argmax_agree_prefill"] for r in v])),
                       source=os.path.basename(v[0]["_file"])))
    wcsv(f"{a.out}/correctness_summary.csv", cs)


if __name__ == "__main__":
    main()
