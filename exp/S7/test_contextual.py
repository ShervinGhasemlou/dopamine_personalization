"""Acceptance tests for the S7 contextual generator + scorer (run on the Mac before any model output exists)."""
from exp.S7.contextual import CATEGORIES, make_ctx_user, score_ctx, icl_prefix, SCORED


def test_reference_targets_score_one_v2():
    bad = 0
    for seed in (0, 1, 2):
        for u in range(0, 130):
            cu = make_ctx_user(u, seed)
            s = score_ctx([t for _, t in cu.eval_pairs[:16]], cu)
            if s["v2"]["overall_acc"] != 1.0:
                bad += 1
            # train targets too
            from exp.common import scorer_v2 as sv
            ax_tr = [cu.spec["per_cat"][c] for c in cu.train_cats]
            for (p, t), ax in zip(cu.train_pairs, ax_tr):
                assert all(v == 1.0 for v in sv.score_axes_v2(t, ax, SCORED).values()), (u, seed, t)
    assert bad == 0


def test_structure():
    for seed in (0, 1):
        for u in range(60):
            cu = make_ctx_user(u, seed)
            assert len(cu.train_pairs) == 20 and len(cu.eval_pairs) == 48
            assert sorted(cu.eval_cats[:16]) == sorted(CATEGORIES * 4)
            assert sorted(cu.train_cats) == sorted(CATEGORIES * 5)
            fm = [cu.spec["per_cat"][c]["format"] for c in CATEGORIES]
            assert len(set(fm)) == 4
            vb = [cu.spec["per_cat"][c]["verbosity"] for c in CATEGORIES]
            assert len(set(vb)) == 2 and sorted(vb.count(v) for v in set(vb)) == [2, 2]
            trs = {p for p, _ in cu.train_pairs}
            # held-out subjects: no test subject appears in a train prompt
            tr_sub = {p.split(" about ")[-1].split(" of ")[-1].split(" know about ")[-1] for p in trs}
            for p, _ in cu.eval_pairs:
                assert p not in trs
            assert icl_prefix(cu).count("\n\n") == 8


def test_global_style_cannot_win():
    """Best single fixed style (oracle for one category applied to all) scores <= 1/4 format, <= 1/2 verbosity."""
    cu = make_ctx_user(0, 0)
    for c in CATEGORIES:
        ax = cu.spec["per_cat"][c]
        texts = []
        from steer.data.synthetic_users import render_target, neutral_facts
        for p, _ in cu.eval_pairs[:16]:
            texts.append(render_target(neutral_facts("x"), ax))
        s = score_ctx(texts, cu)["v2"]
        assert s["axis_acc"]["format"] == 0.25 and s["axis_acc"]["verbosity"] <= 0.5
