import copy
import pytest
import torch
from safetensors.torch import save_file
from safetensors import safe_open

from dopamine import Dopamine, causal_nll


TOKENS = torch.tensor([[1, 4, 7, 8], [1, 5, 9, 10]])


def adapter_for(base):
    return Dopamine(base, ["user_a", "user_b", "user_c"], backbone_id="tiny-fixture")


def randomize(adapter):
    with torch.no_grad():
        for mode in adapter.modes:
            mode.normal_(std=0.1)


def test_zero_is_exact_noop_and_counts(base):
    expected = base(TOKENS, use_cache=False).logits
    adapter = adapter_for(base)
    actual = adapter(TOKENS, [0, 1]).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert adapter.parameters_per_user == 2 * 16
    assert sum(p.numel() for p in adapter.parameters() if p.requires_grad) == 3 * 2 * 16
    assert all(not p.requires_grad for p in base.parameters())
    adapter.train()
    assert not base.training


def test_matches_independent_bias_reference(base):
    reference = copy.deepcopy(base)
    adapter = adapter_for(base)
    randomize(adapter)
    with torch.no_grad():
        for i, layer in enumerate(reference.model.layers):
            bias = adapter.modes[0][i].detach().clone()
            if layer.mlp.down_proj.bias is not None:
                bias += layer.mlp.down_proj.bias.detach()
            layer.mlp.down_proj.bias = torch.nn.Parameter(bias)
    actual = adapter(TOKENS[:1], [0]).logits
    expected = reference(TOKENS[:1], use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_backward_and_adam_leave_backbone_and_inactive_users_unchanged(base):
    frozen = {k: v.clone() for k, v in base.state_dict().items()}
    adapter = adapter_for(base)
    optimizer = torch.optim.Adam(adapter.modes.parameters(), lr=0.01)
    for user in [0, 1]:
        before = [p.detach().clone() for p in adapter.modes]
        optimizer.zero_grad(set_to_none=True)
        outputs = adapter(TOKENS, [user, user], labels=TOKENS)
        outputs.loss.backward()
        assert adapter.modes[user].grad is not None
        assert bool((adapter.modes[user].grad.norm(dim=-1) > 0).all())
        for i, mode in enumerate(adapter.modes):
            if i != user:
                assert mode.grad is None
        assert all(p.grad is None for p in base.parameters())
        optimizer.step()
        assert not torch.equal(adapter.modes[user], before[user])
        for i, mode in enumerate(adapter.modes):
            if i != user:
                torch.testing.assert_close(mode, before[i], rtol=0, atol=0)
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)


def test_mixed_rows_match_separate_forwards_and_restore_frozen_context(base):
    expected_frozen = base(TOKENS, use_cache=False).logits
    adapter = adapter_for(base)
    randomize(adapter)
    batch = torch.cat([TOKENS, TOKENS[:1]], dim=0)
    ids = [2, 0, 2]
    together = adapter(batch, ids).logits
    apart = torch.cat([
        adapter(batch[i:i+1], [u]).logits for i, u in enumerate(ids)
    ])
    torch.testing.assert_close(together, apart, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(together[0], expected_frozen[0])
    torch.testing.assert_close(base(TOKENS, use_cache=False).logits,
                               expected_frozen, rtol=0, atol=0)


def test_cached_generation_matches_uncached_and_individual_rows(base):
    adapter = adapter_for(base)
    randomize(adapter)
    inputs = torch.tensor([[0, 1, 4], [1, 5, 9]])
    mask = (inputs != 0).long()
    kwargs = dict(user_ids=[2, 0], attention_mask=mask, max_new_tokens=4, pad_token_id=0)
    together = adapter.generate(inputs, **kwargs, use_cache=True)
    uncached = adapter.generate(inputs, **kwargs, use_cache=False)
    assert torch.equal(together, uncached)
    for i, user in enumerate([2, 0]):
        row = inputs[i:i+1, mask[i].bool()]
        separate = adapter.generate(
            row, [user], torch.ones_like(row), max_new_tokens=4, pad_token_id=0,
        )
        assert torch.equal(together[i, -4:], separate[0, -4:])


def test_checkpoint_roundtrip_and_identity_guard(base, tmp_path):
    adapter = adapter_for(base)
    randomize(adapter)
    original = [p.clone() for p in adapter.modes]
    path = tmp_path / "modes.safetensors"
    adapter.save_modes(path)
    with safe_open(str(path), framework="pt") as handle:
        assert set(handle.keys()) == {"user_0", "user_1", "user_2"}
    with torch.no_grad():
        for mode in adapter.modes:
            mode.zero_()
    adapter.load_modes(path)
    for actual, expected in zip(adapter.modes, original):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    adapter.save_modes(path, storage_dtype=torch.float16)
    adapter.load_modes(path)
    for actual, expected in zip(adapter.modes, original):
        torch.testing.assert_close(actual, expected.half().float(), rtol=0, atol=0)
    adapter.backbone_id = "different-checkpoint"
    with pytest.raises(ValueError, match="identity"):
        adapter.load_modes(path)


def test_invalid_checkpoint_does_not_partially_mutate(base, tmp_path):
    adapter = adapter_for(base)
    good = tmp_path / "good.safetensors"
    bad = tmp_path / "bad.safetensors"
    adapter.save_modes(good)
    with safe_open(str(good), framework="pt") as handle:
        meta = handle.metadata()
    save_file({
        "user_0": torch.ones(2, 16),
        "user_1": torch.full((2, 16), float("nan")),
        "user_2": torch.ones(2, 16),
    }, str(bad), metadata=meta)
    with pytest.raises(ValueError, match="Nonfinite"):
        adapter.load_modes(bad)
    assert all(bool((mode == 0).all()) for mode in adapter.modes)


def test_bfloat16_backbone_has_fp32_mode_gradients(base):
    base = base.to(dtype=torch.bfloat16)
    adapter = adapter_for(base)
    outputs = adapter(TOKENS, [0, 1], labels=TOKENS)
    outputs.loss.backward()
    assert outputs.logits.dtype == torch.bfloat16
    assert adapter.modes[0].dtype == torch.float32
    assert adapter.modes[0].grad.dtype == torch.float32
    assert bool(torch.isfinite(adapter.modes[0].grad).all())


def test_invalid_ids_and_checkpointing_fail_explicitly(base):
    adapter = adapter_for(base)
    for ids, kind in [([0], ValueError), ([0, 3], IndexError), ([0.0, 1.0], TypeError)]:
        with pytest.raises(kind):
            adapter(TOKENS, ids)
    with pytest.raises(ValueError, match="already attached"):
        adapter_for(base)
    base.gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="checkpointing"):
        adapter(TOKENS, [0, 1])
    base.gradient_checkpointing_disable()
    adapter.close()
    with pytest.raises(RuntimeError, match="closed"):
        adapter(TOKENS, [0, 1])


def test_unsupported_generation_does_not_leak_mode_context(base):
    adapter = adapter_for(base)
    with pytest.raises(ValueError, match="num_beams"):
        adapter.generate(TOKENS, [0, 1], torch.ones_like(TOKENS), num_beams=2)
    bad = torch.tensor([[1, 4, 0], [1, 5, 9]])
    with pytest.raises(ValueError, match="left padding"):
        adapter.generate(bad, [0, 1], (bad != 0).long())
    assert adapter._active.get() is None


def test_causal_loss_masks_prompt_and_padding():
    logits = torch.randn(2, 5, 11, requires_grad=True)
    labels = torch.tensor([[-100, -100, 3, 4, -100], [-100, 5, 6, 7, 8]])
    nll, counts = causal_nll(logits, labels)
    expected0 = -logits[0, [1, 2]].log_softmax(-1)[torch.arange(2), [3, 4]].sum()
    expected1 = -logits[1, :4].log_softmax(-1)[torch.arange(4), [5, 6, 7, 8]].sum()
    torch.testing.assert_close(nll, torch.stack([expected0, expected1]))
    assert counts.tolist() == [2, 4]
    nll.sum().backward()
    assert bool((logits.grad[:, -1] == 0).all())
    assert bool((logits.grad[0, 0] == 0).all())
