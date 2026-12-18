# exp/common: shared code for the new experiments

Run every module from the repository root (the directory that contains steer/ and exp/), e.g.
`python -m exp.common.test_scorer_v2` or `python -m pytest -q -p no:cacheprovider exp/common/test_scorer_v2.py`.
Set DOPA_ROOT to the repository root if you run from elsewhere, and HF_HUB_CACHE to your Hugging Face cache.

| module | what it does |
|---|---|
| `scorer_v2.py` | v1 (submitted detectors), v2 (format fix + casing-identifiability fix, primary), v2f (format fix only). `score_texts(texts, axes)` returns {"v1","v2","v2f"} aggregates with the same keys as `evaluate_generation`; `oracle_scores(eval_pairs, axes, gen_n)` scores the reference targets. |
| `test_scorer_v2.py` | acceptance test (users 0-129 x seeds 0-2, all 46,800 reference targets) |
| `capture.py` | runs the original steer drivers unchanged and records generations + v2/v2f/oracle scores per row into a ResultWriter database |
| `gen.py` | `generate_batched` (left padding, greedy, 64 new tokens) and `evaluate_generation_v2` (drop-in for steer's evaluate_generation that also returns v2/v2f/oracle/texts; `batched=False` = submitted per-prompt path) |
| `writer.py` | `ResultWriter(path, stream).write(...)`: SQLite with the submitted `runs` columns plus stream, variant, task, scorer, v2 scores, oracle scores and generations |
| `shard.py` | `my_users(n, shard, nshards)` (= the drivers' `u % nshards == shard` rule) and a launcher that runs one process per shard |
| `stats.py` | `paired_bootstrap(a, b, strata)` (10,000 resamples of users, stratified by seed; 95% and 90% percentile CIs), `tost(a, b, delta, strata)` |
| `fetch_hf.py` | GET-based downloads from the Hugging Face Hub (or a mirror) into the hub layout, with size and sha256 checks |

Notes:
- LoRA initialization in the submitted code draws from the global torch RNG once per user in process order, so sharding
  changes the initialization of every LoRA user relative to a single-process run.
- Amazon splits use `hash(user_id)`; all new runs set PYTHONHASHSEED=0 so that every method sees the same split. These
  are not the splits of the submitted runs, whose processes used unfixed hash salts.
- steer/common/config.py: qwen2.5-7b and llama3.2-1b/3b are base models; the other Qwen2.5 models are -Instruct.
