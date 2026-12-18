"""Unit tests for the deterministic, analytic pieces of the efficiency reframing
and the lexical task — everything that can be checked without a GPU run."""

import unittest

from steer.common.config import (
    AXES_LEXICAL,
    DataHP,
    DTYPE_BYTES,
    MODELS,
    PRIMARY_MODEL,
    SCORED_AXES_LEXICAL,
    task_axes,
)
from steer.data.synthetic_users import (
    make_user_data,
    REGISTER_LEXICON,
    REGISTER_SIGNATURES,
    render,
)
from steer.eval import efficiency as eff, flops
from steer.eval.personalization_eval import detect_register


class FlopsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = MODELS[PRIMARY_MODEL]

    def test_forward_is_two_n(self) -> None:
        self.assertEqual(
            flops.base_forward_flops_per_token(self.spec),
            2.0 * flops.non_embedding_params(self.spec),
        )

    def test_backward_depth_fraction(self) -> None:
        self.assertAlmostEqual(flops.backward_depth_fraction(self.spec, "last25"), 0.25)
        self.assertAlmostEqual(flops.backward_depth_fraction(self.spec, "all"), 1.0)
        self.assertAlmostEqual(
            flops.backward_depth_fraction(self.spec, "middle50"), 0.75
        )

    def test_delta_storage_bytes(self) -> None:
        self.assertEqual(flops.delta_storage_bytes(64, "fp32"), 256)
        self.assertEqual(flops.delta_storage_bytes(4341760, "fp16"), 8683520)
        with self.assertRaises(ValueError):
            flops.delta_storage_bytes(10, "float7")

    def test_adapter_inference_mode_cheaper_than_base(self) -> None:
        base = flops.base_forward_flops_per_token(self.spec)
        tg = flops.adapter_inference_flops_per_token(
            "taugate_ttl", self.spec, {"subset": "last25"}
        )
        self.assertLess(tg, base / 100.0)
        self.assertEqual(
            flops.adapter_inference_flops_per_token("lora_ttl", self.spec), 0.0
        )
        self.assertGreater(
            flops.adapter_inference_flops_per_token(
                "lora_unmerged", self.spec, {"lora_r": 8}
            ),
            tg,
        )

    def test_adaptation_mode_cheaper_than_full(self) -> None:
        tg = flops.adaptation_flops(self.spec, "taugate_ttl", 60, 1024, "last25")
        lora = flops.adaptation_flops(self.spec, "lora_ttl", 60, 1024, "last25")
        self.assertLess(tg, lora)

    def test_dtype_table(self) -> None:
        self.assertEqual(DTYPE_BYTES["fp32"], 4)
        self.assertEqual(DTYPE_BYTES["int8"], 1)


class EfficiencyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = MODELS[PRIMARY_MODEL]
        self.base = {"eval_ce": 3.0, "overall_acc": 0.3, "n": 100}

    def _row(self, method, ce, params, optbytes, hp):
        metrics = {
            "eval_ce": ce,
            "overall_acc": 0.3,
            "trainable_params": params,
            "optimizer_bytes": optbytes,
            "kl_drift": 1.0,
            "generic_ce_delta": 0.1,
            "n": 100,
        }
        return eff.compute_row(
            method, metrics, self.base, self.spec, hp, steps=60, tokens_per_step=1024
        )

    def test_dnll_sign(self) -> None:
        row = self._row("taugate_ttl", 2.5, 40960, 327744, {"subset": "last25"})
        self.assertAlmostEqual(row.dnll, 0.5)

    def test_modecode_stored_params_is_code_dim(self) -> None:
        row = self._row(
            "modecode_ttl", 2.9, 64, 516, {"subset": "last25", "code_dim": 64}
        )
        self.assertEqual(row.cost.stored_params, 64)
        self.assertEqual(row.cost.delta_bytes_fp32, 256)

    def test_modecode_beats_lora_per_param(self) -> None:
        mc = self._row(
            "modecode_ttl", 2.9, 64, 516, {"subset": "last25", "code_dim": 64}
        ).flat()
        lora = self._row("lora_ttl", 0.05, 4341760, 34735872, {}).flat()
        self.assertGreater(mc["dnll_per_param"], lora["dnll_per_param"])
        self.assertGreater(
            mc["dnll_per_storedbyte_fp16"], lora["dnll_per_storedbyte_fp16"]
        )

    def test_zero_param_ratio_is_nan(self) -> None:
        row = self._row("prompt_only", 2.9, 0, 0, {}).flat()
        self.assertNotEqual(row["dnll_per_param"], row["dnll_per_param"])  # nan


class LexicalDataTest(unittest.TestCase):
    def test_task_axes_lexical(self) -> None:
        axes, scored = task_axes("lexical")
        self.assertEqual(axes, AXES_LEXICAL)
        self.assertEqual(scored, SCORED_AXES_LEXICAL)
        self.assertIn("register", scored)

    def test_register_substitution_applied(self) -> None:
        facts = ["enzymes play an important role in the world", "experts study them"]
        out = render(facts, {"register": "gaming", "verbosity": "normal"}, "lexical")
        self.assertIn("clutch", out)  # important -> clutch
        self.assertIn("lobby", out)  # world -> lobby
        self.assertNotIn("important", out)

    def test_neutral_register_unchanged(self) -> None:
        facts = ["experts study the world in great detail"]
        out = render(facts, {"register": "neutral", "verbosity": "normal"}, "lexical")
        self.assertIn("experts", out)
        self.assertIn("world", out)

    def test_generic_pairs_have_no_register(self) -> None:
        ud = make_user_data(7, DataHP(), n_train=3, task="lexical")
        # generic (regression) targets stay neutral regardless of the user's register
        self.assertEqual(detect_register(ud.generic_pairs[0][1]), "neutral")


class RegisterDetectorTest(unittest.TestCase):
    def test_exact_on_rendered_targets(self) -> None:
        hp = DataHP()
        correct = total = 0
        for uid in range(15):
            ud = make_user_data(uid, hp, n_train=3, task="lexical")
            reg = ud.axes["register"]
            for _, tgt in ud.train_pairs:
                total += 1
                correct += int(detect_register(tgt) == reg)
        self.assertEqual(correct, total)

    def test_neutral_text_detects_neutral(self) -> None:
        self.assertEqual(
            detect_register("a plain neutral sentence about nothing"), "neutral"
        )

    def test_signatures_are_disjoint(self) -> None:
        seen = {}
        for reg, sigs in REGISTER_SIGNATURES.items():
            for w in sigs:
                self.assertNotIn(w, seen, f"{w} shared by {reg} and {seen.get(w)}")
                seen[w] = reg

    def test_lexicon_covers_all_registers(self) -> None:
        self.assertEqual(set(REGISTER_LEXICON), set(AXES_LEXICAL["register"]))
