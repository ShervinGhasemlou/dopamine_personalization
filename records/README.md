# records: the per-user rows behind the result tables

One CSV per run database or record family. Each database export keeps every column of the `runs` table of
exp/common/writer.py except host, git_rev, created_at and gens_json (the generated texts); `row_id` is the row's id in
the source database, so the CSV order is the order in which the rows were written. An empty cell is NULL. In
metrics_json, the Amazon reviewer id (S2) and the generated texts (in-context runs of S1 and S7) are removed; Amazon
users are identified by their index in the 2,000-user pool of exp/setup/amazon_data.py (user_id in S2, user in S3).
For the rows of S1/controls.csv with variant 'deranged', metrics_json adds src_axes_acc_v2: the v2 style accuracy of
the row's generations against the preferences of the user who owns the borrowed state, which exp/S1/analyze.py
otherwise computes from the generated texts (results/S1/deranged_source_following.csv).

`index.csv` lists each file, the database or record files it restores to, the result tables it reproduces and where
the paper uses them. S3 (Amazon) and S5 (systems) records are JSON lines in the experiment code; their CSVs have one
row per record, and there an empty cell means that the record has no such field, `null` is None, `true`/`false` are
booleans, lists are JSON, and a cell in double quotes is a JSON string (a string that would otherwise read as a number,
e.g. "60"). S5 records are per training user or per serving run (`meta` rows describe the run).

Reproducing the tables (no GPU): from the archive root,

    python -m exp.common.restore_records          # writes runs/ and archive/*.db
    python -m exp.S1.analyze --runs runs/S1 --out results/S1
    python -m exp.S2.analyze select; python -m exp.S2.analyze test
    DOPA_ROOT=. python -m exp.S3.aggregate > results/S3/tables.md; DOPA_ROOT=. python -m exp.S3.atypicality > results/S3/atypicality.txt
    DOPA_ROOT=. python -m exp.S3.select_val
    python -m exp.S4.summarize_rest; python -m exp.S4.summarize_pca; python -m exp.S4.summarize_reopt_test
    python -m exp.S5.summarize --runs runs/S5 --out results/S5
    python -m exp.S7.summarize --db runs/S7/ctx.db --variant ctx --out results/S7/summary_ctx
    python -m exp.S7.summarize --db runs/S7/ctx.db --variant val --out results/S7/ctx_val_prompt32
    python -m exp.S7.summarize --db runs/S7/orig.db --variant orig --out results/GAP/s7_orig
    python -m exp.GAP.p4_analyze --p4db runs/GAP/p4syn/results.db --s1db runs/S1/matched/results.db --pooled runs/GAP/pooled/results.db --s1pooled runs/S1/pooled/results.db --out results/GAP
    python -m exp.GAP.ctx_analyze --gap runs/GAP/ctx/ctx.db --s7 runs/S7/ctx.db --out results/GAP
    python -m exp.GAP.s2ctx_analyze --db runs/GAP/s2ctx/s2ctx.db --s7 runs/S7/ctx.db --out results/GAP
    python -m exp.GAP.pooled_retest; python -m exp.GAP.s4_summarize      # write to runs/GAP/analysis/

with PYTHONHASHSEED=0. Each command rewrites the corresponding tables in results/ (results/GAP/pooled_retest.csv and
s4_*.csv are the files that the last two commands write to runs/GAP/analysis/). S1/ntrain_sweep.csv and S1/lexical.csv
come out empty: those two analyses are not reported and their runs are not included.

Notes:
- S4/layers.csv and S4/pca_project_gpu.csv (eval-time zeroing variants only) hold all 100 test users of the complete
  runs. results/S4/layers_trained.csv and layers_evalzero.csv (Section 7.1, Figure 2a) were computed from the rows
  with in_results_table = 1 (24 to 28 users per variant), the rows available when the tables were made;
  restore_records restores only those unless --all-rows is given.
- S4/code_reopt_test.csv holds ten databases (column source_db); S4/pca_project.csv, S4/code_reopt_test.csv and
  S4/mech.csv come from CPU runs, every other S4 file from GPU runs (no paired comparison mixes the two).
- S4/structure_per_user.csv gives, for the 100 archived seed-0 states that exp/S4/structure.py analyses, each user's
  preference values, squared norm, squared norm after subtracting the mean state, the share of the squared norm that
  the mean accounts for (its median is energy_frac_mean_per_user_median in results/S4/structure_summary.json) and the
  leave-one-out probe prediction for each axis and ridge penalty (their accuracies are results/S4/structure_probes.csv).
  The other structure tables (cosine by shared axes, energy per layer, PCA capture) describe pairs of users, layers or
  basis sizes and have no per-user rows here.
- LongLaMP user ids (Amazon reviewer ids for product reviews, Reddit user names for topic writing) are replaced by
  PR001-PR130 and TW001-TW130, numbered in the sort order of the original ids, in results/S6 and records/S6. The test
  users are those of the scores_test files and the validation users those of the scores_val files; exp/S6/data.py
  selects both from the public dataset.
- results/S6 also holds the LongLaMP per-user scores of the test users (*_scores_test.csv) and the leak check
  (leak_*.csv); the users with max_rougeL_target_vs_profile >= 0.5 are the ones dropped in *_nodup.csv. The scores are
  rounded to 5 decimals, so means recomputed from them match the summaries to about 1e-5.
