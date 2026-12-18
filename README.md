# Supplementary material (revised version)

This archive contains the code, the result tables and the per-user records of the revised paper, and the per-user
results of the submitted version. Method names in the tables follow the code: `steer_ttl` and `dopamine` are Dopamine;
`lora_ttl`, `lora_r8` and `lora8` are LoRA-r8; `steercode_ttl` is DopamineCode (Section 7.3); `taugate_ttl`,
`modecode_ttl` and `ia3_ttl` are the multiplicative states of Section 7.2.

## Layout

- `steer/`: code of the submitted experiments: synthetic users and Amazon profiles (`steer/data`), Dopamine and the
  restricted variants (`steer/models`), LoRA and the other submitted baselines (`steer/baselines`), the v1 detectors
  and metrics (`steer/eval`) and the drivers (`steer/scripts`).
- `exp/`: code of the new experiments, one package per group (table below). `exp/common` holds the v2 scorer
  (`scorer_v2.py`, acceptance test `test_scorer_v2.py`), the paired bootstrap and equivalence test (`stats.py`),
  `restore_records.py` (below) and shared utilities (`exp/common/README.md`).
- `reference_impl/`: the compact reference implementation submitted with the original version.
- `results/`: the result tables behind the numbers in the paper (CSV, JSON, TXT; `results/S3/tables.md` collects the
  Amazon tables).
- `records/`: the per-user rows (per run for the serving measurements) of every run behind the tables in `results/S1`
  to `results/S7` and `results/GAP`, exported as CSV, one file per run database or record family
  (`records/README.md`; `records/index.csv` maps each file to the tables it reproduces and to the sections of the
  paper). The tables in `results/setup` (scorer acceptance test, reference-target scores, Amazon split check) involve
  no model run; `results/S4/structure_*` are computed from the 100 archived states of the submitted version (per-user
  values in `records/S4/structure_per_user.csv`). The LongLaMP per-user scores are in `results/S6` and `records/S6`;
  there, user ids are replaced by PR001-PR130 and TW001-TW130 (numbered in the sort order of the dataset's ids).
- `submitted_version/`: the per-user results of the submitted version, one CSV per results database (the columns of
  its `runs` table; `metrics_json` holds every metric, and the submitted style accuracy is `overall_acc` in it), and
  the submitted aggregate files.
- `requirements.txt`; `MANIFEST.txt` (sha256 and size of every file).

## Experiment groups (`exp/<group>`, `results/<group>`, `records/<group>`)

| group | content | paper |
|---|---|---|
| S1 | Dopamine and LoRA-r8 on the synthetic task (100 users x 3 seeds), another user's state, pooled states, dose-response, transfer | Sections 6.1, 6.3; Appendix B.2 |
| S2 | compact and training-free baselines, validation grids and selections | Table 1; Appendix C |
| S3 | Amazon ratings: controls, pooled models, tuned Dopamine and LoRA-r8, atypicality, review language modeling | Sections 6.2, 6.3; Appendices B.2, B.4, C |
| S4 | layer subsets, insertion site, evaluation-time zeroing, multiplicative states, state structure, projection and re-optimized codes | Section 7; Appendix D |
| S5 | training cost, mixed-batch serving, numerical agreement of mixed batches | Sections 5.3, 8; Appendix F |
| S6 | LongLaMP: both backbones and both tasks, per-user scores, leak check | Section 6.4; Appendix B.3 |
| S7 | preferences that change with the request; v2 reruns of the cross-model cells | Section 6.5; Appendices B.1, B.5 |
| GAP | tuning grid of Dopamine and LoRA-r8 on the synthetic task, tuned Dopamine and compact baselines on the request-dependent task, the 30-user rerun of the argmax and edit-rate analysis, re-optimized codes on more users, pooled-LoRA retest | Sections 6.1, 6.5, 7.2; Appendices B.5, C, D |
| setup | scorer acceptance test, scores of the reference targets | Appendix A.2 |
| figures | inputs of Figure 2 (`exp/figures/build_fig_inputs.py`) | Figure 2 |

## Running

Run every module from the archive root (`python -m exp.<group>.<module> ...`) with the packages in
`requirements.txt`, plus `rouge-score`, `nltk`, `pandas`, `scipy` and `requests` (and `vllm` for the vLLM serving
comparison only). Set `HF_HUB_CACHE` to a Hugging Face cache that holds the models of `exp/setup/models.txt`
(`exp/common/fetch_hf.py` downloads them), `DOPA_ROOT` to the archive root if you run from elsewhere, and
`PYTHONHASHSEED=0` for every run (the Amazon split of each user depends on `hash(user_id)`).

- Data: Amazon Reviews 2023, Books (`exp/setup/amazon_data.py`, `exp/setup/amazon_process_split.py`); LongLaMP,
  dataset `LongLaMP/LongLaMP` at revision 1856559c (`exp/S6/data.py`).
- Each driver writes one row per user, seed and configuration to an SQLite database (`exp/common/writer.py`); the
  analysis modules (`exp/S1/analyze.py`, `exp/S2/analyze.py`, `exp/S3/aggregate.py`, `exp/S4/summarize_*.py`,
  `exp/S5/summarize.py`, `exp/S6/score.py`, `exp/S7/summarize.py`, `exp/GAP/*analyze.py`, `exp/GAP/s4_summarize.py`)
  turn them into the tables in `results/`.
- Without a GPU, `python -m exp.common.restore_records` rebuilds those databases (and `archive/*.db` from
  `submitted_version/`) from `records/`; the analysis modules then reproduce the tables in `results/S1` to
  `results/S5`, `results/S7`, `results/GAP` and `results/figures` (commands in `records/README.md`). The LongLaMP
  tables are computed from generations, which are not included; their per-user scores are.
- `exp/S7/jobs_*.txt` list the exact arguments of the request-dependent runs.
- The scorer acceptance test needs no GPU: `python -m pytest -q -p no:cacheprovider exp/common/test_scorer_v2.py`.
