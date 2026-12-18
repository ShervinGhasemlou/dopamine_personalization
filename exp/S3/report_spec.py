"""Which tables to build (used by exp.S3.aggregate). Missing cells are skipped."""

import os


def build(A):
    out = []

    def have(c):
        return os.path.isdir(os.path.join(A.RUNS, c.split("@")[0]))

    def cells(spec):
        return [(lab, A.load(c)) for lab, c in spec if have(c)]

    for model, mname, n in (("smol", "smollm2-360m", 300), ("qwen", "qwen2.5-1.5b", 150)):
        arc = A.archive(mname)
        out.append(f"\n## {mname}, Amazon rating, test users 0-{n - 1}\n")
        out.append("Archive (real.db, unpaired splits; aggregate only): " + "; ".join(
            f"{m}{('-r' + str(r)) if r else ''}: n={v['n']} acc={v['acc']:.4f} mae_orig={v['mae_orig']:.4f} ce={v['eval_ce']:.4f}"
            for (m, r), v in sorted(arc.items()) if m in ("base", "steer_ttl") or r == 8))
        P = os.environ.get
        spec = [("dopamine", f"{model}/p1_dop"), ("lora_r8", f"{model}/p1_lora"), ("frozen", f"{model}/p1_base"),
                ("a_global_majority", f"{model}/major_global"), ("b_user_majority", f"{model}/major_user"),
                ("c_pooled_dop", f"{model}/pooled_dop@0"), ("c_pooled_lora", f"{model}/pooled_lora@0"),
                ("d_shuffled_hist_dop", f"{model}/derange_dop"), ("d_shuffled_hist_lora", f"{model}/derange_lora"),
                ("e_icl_k8", f"{model}/icl8"),
                ("pooled+user_dop", f"{model}/pooled_dop@60"), ("pooled+user_lora", f"{model}/pooled_lora@60"),
                ("dop_tuned", f"{model}/p4_dop"), ("lora_tuned", f"{model}/p4_lora")]
        cs = cells(spec)
        if cs:
            out.append(A.table(f"{mname}: all cells, paired vs Dopamine", cs, "dopamine", csv_name=f"{model}_vs_dop.csv"))
            if any(l == "lora_r8" for l, _ in cs):
                out.append(A.table(f"{mname}: paired vs LoRA-r8", cs, "lora_r8", csv_name=f"{model}_vs_lora.csv"))
            if any(l == "b_user_majority" for l, _ in cs):
                out.append(A.table(f"{mname}: paired vs per-user majority", cs, "b_user_majority",
                                   csv_name=f"{model}_vs_usermajor.csv"))
            for fam in ("dop", "lora"):
                if any(l == f"c_pooled_{fam}" for l, _ in cs):
                    out.append(A.table(f"{mname}: paired vs pooled {fam} (no per-user step)", cs, f"c_pooled_{fam}",
                                       csv_name=f"{model}_vs_pooled_{fam}.csv"))
    lm = cells([("frozen", "lm/base"), ("dopamine_default", "lm/dop"), ("lora_r8_default", "lm/lora"),
                ("dopamine_tuned", "lm/dop_tuned"), ("lora_r8_tuned", "lm/lora_tuned")])
    if lm:
        out.append("\n## smollm2-360m, Amazon-LM (review text CE), test users 0-299\n")
        out.append(A.table("Amazon-LM: paired vs frozen (eval_ce; generic_ce in csv)", lm, "frozen",
                           metrics=("eval_ce", "generic_ce"), csv_name="lm_vs_frozen.csv"))
        if any(l == "dopamine_tuned" for l, _ in lm): out.append(A.table("Amazon-LM: paired vs tuned Dopamine", lm, "dopamine_tuned",
                           metrics=("eval_ce", "generic_ce"), csv_name="lm_vs_doptuned.csv"))
    return "\n".join(out)
