"""Run the ORIGINAL steer drivers unchanged while capturing what they generate (shared code).

steer/scripts/run_steer.py and run_real.py store only aggregate v1 metrics. To get v2 scores, the oracle and the raw
generations for every cell without touching steer/, this module wraps (at run time, in-process):
  * steer.eval.personalization_eval.generate      -> records each generated text (the call itself is unchanged)
  * steer.scripts.run_steer.evaluate_generation   -> calls the original, then adds v2/v2f/oracle/texts to its dict
  * steer.scripts.run_real._rating_eval           -> calls the original, records raw rating outputs and gold labels
  * steer.common.db.upsert_run                    -> calls the original (steer-format DB, as archived), then also
                                                     writes the row + captured generations to an exp ResultWriter DB
The original functions compute every stored number; the wrappers only observe.

RNG: LoRA's A matrices are initialised from the global torch CPU RNG, and torch 2.9 seeds that RNG randomly at process
start (measured: torch.initial_seed() differs between two `python -c "import torch"` runs). So with the original code a
LoRA cell is NOT reproducible run to run (Dopamine is: zero init, seeded minibatch order). Option --seed-per-user wraps
run_user() of run_steer/run_real to call torch.manual_seed(1_000_003 * (seed + 1) + user) (CPU and CUDA) at the start of
every user: LoRA init then depends only on (seed, user), not on the process or sharding. It changes no other
computation; rows record it as metrics_json.global_rng_seed (writer DB only). Use it for new results; the reproduction
of archived rows runs without it (original path).

Optional batched-generation check (setup validation): with batched_check=True, after each original evaluation the same
prompts are regenerated with exp.common.gen.generate_batched on the same model state (read-only) and the texts and v1
score are recorded under metrics_json.batched_check.

Usage (as a module):
  python -m exp.common.capture --stream S1 --variant matched --writer-db runs/S1/results.db -- \
      steer.scripts.run_steer --model smollm2-360m --n-users 100 --seed 0 --methods base,steer_ttl --db runs/S1/steer.db
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from typing import Dict, List, Optional

from exp.common import scorer_v2
from exp.common.writer import ResultWriter

_BUF: Dict = {"texts": [], "last": None}


def seed_per_user(seed: int, user: int) -> int:
    return 1_000_003 * (int(seed) + 1) + int(user)


def install_seed_per_user() -> None:
    """Wrap run_user() of the original drivers to reseed the global torch RNG per (seed, user)."""
    import torch

    # positional layout of run_user: run_steer (base, tok, model_name, ud, train, data, device, conn, seed, ...);
    # run_real (base, tok, model_name, ud, train, device, conn, seed, ...)
    for modname, uid_of, seed_pos in (("steer.scripts.run_steer", lambda ud: ud.user_id, 8),
                                      ("steer.scripts.run_real", lambda ud: ud.user_id_int, 7)):
        mod = importlib.import_module(modname)
        if getattr(mod, "_seed_per_user_installed", False):
            continue
        orig = mod.run_user

        def wrapped(*args, _orig=orig, _uid_of=uid_of, _sp=seed_pos, **kw):
            ud = args[3]
            seed = args[_sp] if len(args) > _sp else kw["seed"]
            s = seed_per_user(seed, _uid_of(ud))
            torch.manual_seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
            _BUF["rng_seed"] = s
            return _orig(*args, **kw)

        mod.run_user = wrapped
        mod._seed_per_user_installed = True


def install(writer: Optional[ResultWriter], variant: str = "", batched_check: bool = False,
            batched_bs: int = 16) -> None:
    import steer.common.db as sdb
    import steer.eval.personalization_eval as pe

    if getattr(pe, "_capture_installed", False):
        return
    orig_generate = pe.generate

    def rec_generate(*a, **k):
        t = orig_generate(*a, **k)
        _BUF["texts"].append(t)
        return t

    pe.generate = rec_generate
    orig_eval = pe.evaluate_generation

    def wrapped_eval(model, tok, eval_pairs, axes, device, prefix="", gen_n=20, max_new_tokens=64, scored_axes=None):
        _BUF["texts"] = []
        out = orig_eval(model, tok, eval_pairs, axes, device, prefix=prefix, gen_n=gen_n,
                        max_new_tokens=max_new_tokens, scored_axes=scored_axes)
        texts = list(_BUF["texts"])
        sc = scorer_v2.score_texts(texts, axes, scored_axes)
        if abs(sc["v1"]["overall_acc"] - out["overall_acc"]) > 1e-12:
            raise RuntimeError("capture: v1 rescoring of captured texts differs from the original evaluation")
        out = dict(out)
        out.update({"v2": sc["v2"], "v2f": sc["v2f"], "texts": texts,
                    "oracle": scorer_v2.oracle_scores(eval_pairs, axes, len(texts), scored_axes),
                    "oracle_reach": scorer_v2.oracle_scores_reachable(eval_pairs, axes, tok, len(texts),
                                                                      max_new_tokens, scored_axes)})
        if batched_check:
            from exp.common.gen import generate_batched

            prompts = [p for p, _ in list(eval_pairs)[: len(texts)]]
            tb = generate_batched(model, tok, prompts, device, prefix, max_new_tokens, batched_bs)
            sb = scorer_v2.score_texts(tb, axes, scored_axes)
            out["batched"] = {"texts": tb, "overall_acc_v1": sb["v1"]["overall_acc"],
                              "overall_acc_v2": sb["v2"]["overall_acc"],
                              "n_identical": sum(a == b for a, b in zip(texts, tb)), "n": len(texts)}
        _BUF["last"] = out
        return out

    pe.evaluate_generation = wrapped_eval
    for modname in ("steer.scripts.run_steer",):
        if modname in sys.modules:
            sys.modules[modname].evaluate_generation = wrapped_eval

    orig_upsert = sdb.upsert_run

    def wrapped_upsert(conn, method, model, user_id, seed, hp, metrics):
        orig_upsert(conn, method, model, user_id, seed, hp, metrics)
        if writer is not None:
            m = dict(metrics)
            if _BUF.get("rng_seed") is not None:
                m["global_rng_seed"] = _BUF["rng_seed"]
            writer.write(method, model, user_id, seed, hp, m, variant=variant, task=hp.get("task"),
                         gen=_BUF["last"])
        _BUF["last"] = None

    sdb.upsert_run = wrapped_upsert
    pe._capture_installed = True


def install_real() -> None:
    """Extra hooks for steer.scripts.run_real (Amazon): record raw rating generations and gold labels."""
    import steer.eval.personalization_eval as pe
    import steer.scripts.run_real as rr

    if getattr(rr, "_capture_installed", False):
        return
    orig_gen = rr.generate
    orig_rating_eval = rr._rating_eval

    def rec_gen(*a, **k):
        t = orig_gen(*a, **k)
        _BUF["texts"].append(t)
        return t

    def wrapped_rating_eval(model, tok, eval_pairs, gold, device):
        _BUF["texts"] = []
        out = orig_rating_eval(model, tok, eval_pairs, gold, device)
        _BUF["last"] = {"texts": list(_BUF["texts"]), "rating_gold": list(gold),
                        "rating_preds": [rr.parse_rating(t) for t in _BUF["texts"]]}
        return out

    if rr.generate is not pe.generate:  # run_real imported before install(): it holds the unwrapped generate
        rr.generate = rec_gen
    rr._rating_eval = wrapped_rating_eval
    rr._capture_installed = True


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: python -m exp.common.capture [opts] -- <module> [module args]")
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--writer-db", required=True)
    ap.add_argument("--batched-check", action="store_true")
    ap.add_argument("--seed-per-user", action="store_true",
                    help="reseed the global torch RNG per (seed, user) at the start of each user (LoRA init)")
    a = ap.parse_args(argv[:i])
    target, rest = argv[i + 1], argv[i + 2 :]
    if os.environ.get("STEER_HF_HUB"):  # optional override of steer's hard-coded ~/.cache/huggingface/hub
        import steer.common.config as cfg

        cfg.HF_HUB = os.environ["STEER_HF_HUB"]
    writer = ResultWriter(a.writer_db, a.stream)
    install(writer, a.variant, a.batched_check)
    mod = importlib.import_module(target)
    if target == "steer.scripts.run_steer":
        mod.evaluate_generation = sys.modules["steer.eval.personalization_eval"].evaluate_generation
    if target in ("steer.scripts.run_real", "exp.setup.run_real_subset"):
        install_real()
    if a.seed_per_user:
        install_seed_per_user()
    sys.argv = [target] + rest
    mod.main()


if __name__ == "__main__":
    main()
