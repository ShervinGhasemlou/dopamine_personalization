"""Write figure-ready summary CSVs (results/figures/*.csv) from the stream result files.
Every row is copied from a stream CSV; nothing is recomputed except tok/s medians already in serve_summary.
Cell CIs: where the stream file has only paired-difference CIs (no per-cell CI), ci_lo = ci_hi = mean (no band).
Run: python3 -I exp/figures/build_fig_inputs.py results
"""
import csv, sys, pathlib
R = pathlib.Path(sys.argv[1]); O = R / "figures"; O.mkdir(exist_ok=True)
def rd(p): return list(csv.DictReader(open(R / p)))
def wr(name, hdr, rows):
    with open(O / name, "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
# Fig 1: contextual task across scale (results/S7/summary_ctx_cells.csv)
mm = {"base": "frozen", "steer_ttl": "dopamine", "lora_ttl": "lora_r8", "icl8": "icl_k8"}
rows = []
for r in rd("S7/summary_ctx_cells.csv"):
    m = mm.get(r["cell"]) or ("prompt32" if r["cell"].startswith("prompt32") else None)
    if m:
        v = float(r["overall_acc_v2"]); rows.append([r["model"], m, v, v, v, r["n_units"]])
wr("scale.csv", ["model", "method", "mean", "ci_lo", "ci_hi", "n"], rows)
# Fig analysis (a): layers (results/S4/layers_trained.csv, layers_evalzero.csv)
lmap = {"mlp_all": "all", "mlp_every2": "every2", "mlp_every4": "every4", "mlp_first": "first_third",
        "mlp_middle": "middle_third", "mlp_last": "last_third", "mlp_L0": "layer_0", "mlp_L8": "layer_8",
        "mlp_L16": "layer_16", "mlp_L24": "layer_24", "mlp_L31": "layer_31"}
rows = [[lmap[r["variant"]], "trained", r["v2"], r["v2"], r["v2"], r["n_users"]] for r in rd("S4/layers_trained.csv") if r["variant"] in lmap]
zmap = {"lz_keep_every2": "every2", "lz_keep_every4": "every4"}
rows += [[zmap[r["variant"]], "zeroed", r["v2"], r["v2"], r["v2"], r["n_users"]] for r in rd("S4/layers_evalzero.csv") if r["variant"] in zmap]
wr("analysis_layers.csv", ["row", "mode", "mean", "ci_lo", "ci_hi", "n"], rows)
# (b): PCA, LOO projection with mean (pca_project.csv), re-optimized codes k64 (code_reopt_test.csv), refs
rows = []
for r in rd("S4/pca_project.csv"):
    v = r["variant"]
    if v.startswith("loo_mean_k"):
        rows.append([v.split("_k")[1], "projection", r["v2"], r["v2"], r["v2"], r["n_users"]])
    if v == "full":
        rows.append(["", "full", r["v2"], r["v2"], r["v2"], r["n_users"]])
for r in rd("S4/code_reopt_test.csv"):
    if r["variant"] == "mean_k64_lr1_s60" and r["ref"] == "full":
        rows.append(["64", "codes", r["v2"], r["v2"], r["v2"], r["n_users"]])
# frozen reference: the frozen model on users 0-99 of seed 0, the users of pca_project (S1 matched_cells, base, seed 0)
for r in rd("S1/matched_cells.csv"):
    if r["method"] == "base" and r["seed"] == "0":
        rows.append(["", "frozen", r["acc_v2"], r["acc_v2"], r["acc_v2"], r["n_users"]])
wr("analysis_pca.csv", ["k", "method", "mean", "ci_lo", "ci_hi", "n"], rows)
# (c): serving, SmolLM2 HF eager (serve_summary.csv); vLLM omitted (different engine)
smap = {"frozen": "frozen", "dopamine": "dopamine", "lora_bmm": "lora_perrow", "lora_merged_seq": "lora_merged"}
rows = [[r["K"], smap[r["method"]], r["median_tokens_per_s"], "", "", r["n_reps"]] for r in rd("S5/serve_summary.csv")
        if r["model"] == "smollm2-360m" and r["method"] in smap]
wr("analysis_serving.csv", ["k", "method", "mean", "ci_lo", "ci_hi", "n"], rows)
print("wrote", sorted(p.name for p in O.iterdir()))
# Controls (synthetic): results/S1/matched_cells.csv (seed=all) and p2_specificity deranged acc 0.305 from S1 report
def cell(rows, meth):
    for r in rows:
        if r["method"] == meth and r["seed"] == "all": return r
mc = rd("S1/matched_cells.csv")
rows = []
for meth, cond, ser in [("steer_ttl", "own", "dopamine"), ("lora_r8", "own", "lora_r8"), ("pooled_steer_ttl", "pooled", "dopamine"),
                        ("pooled_lora_ttl", "pooled", "lora_r8"), ("icl_k8", "icl", "icl_k8"), ("base", "frozen", "frozen")]:
    r = cell(mc, meth)
    if r: rows.append([cond, ser, r["acc_v2"], r["acc_v2"], r["acc_v2"], r["n_users"]])
p2 = rd("S1/p2_specificity.csv")
for r in p2:
    if r["seed"] == "all" and r["metric"] == "v2" and r["control"] == "deranged":
        ser = {"steer_ttl": "dopamine", "lora_r8": "lora_r8"}[r["method"]]
        rows.append(["other", ser, r["control_mean"], r["control_mean"], r["control_mean"], r["n"]])
wr("controls_synthetic.csv", ["condition", "method", "mean", "ci_lo", "ci_hi", "n"], rows)
# dose: deranged_dose_response.csv
rows = [[r["n_axes_agree_with_source"], {"steer_ttl": "dopamine", "lora_r8": "lora_r8"}[r["method"]], r["acc_v2_own_axes"],
         r["acc_v2_own_axes"], r["acc_v2_own_axes"], r["n_cells"]] for r in rd("S1/deranged_dose_response.csv")]
wr("controls_dose.csv", ["shared_axes", "method", "mean", "ci_lo", "ci_hi", "n"], rows)
# Controls (Amazon, SmolLM2): results/S3/smol_vs_dop.csv
amap = {"dopamine": ("own", "dopamine"), "lora_r8": ("own", "lora_r8"), "frozen": ("frozen", "frozen"),
        "a_global_majority": ("majority_global", "majority"), "b_user_majority": ("majority_user", "majority"),
        "c_pooled_dop": ("pooled", "dopamine"), "c_pooled_lora": ("pooled", "lora_r8"),
        "d_shuffled_hist_dop": ("other", "dopamine"), "d_shuffled_hist_lora": ("other", "lora_r8"), "e_icl_k8": ("icl", "icl_k8")}
rows = [[*amap[r["cell"]], r["acc"], r["acc"], r["acc"], r["n"]] for r in rd("S3/smol_vs_dop.csv") if r["cell"] in amap]
wr("controls_amazon.csv", ["condition", "method", "mean", "ci_lo", "ci_hi", "n"], rows)
print("wrote", sorted(p.name for p in O.iterdir()))
