"""`[training.speed]`: the option table, its refusals, and what it patches on a MoE model."""
import pytest
import torch

from tailcyclenet.pose.model import build_model
from tailcyclenet.pose.speed import (DEFAULTS, apply_training_speedups, decoder_blocks, patch_encoder_blocks,
                                     reset_compiled, speed_options)
from tests.helpers import SMALL

BOX = {**SMALL, 'box_prompt': 'film'}


def test_defaults_and_off_switch():
    assert speed_options({}) == {**DEFAULTS}
    assert speed_options({})['autocast_bf16'] == []
    assert speed_options({})['compile'] == []
    off = speed_options({'speed': {'enabled': False}})
    assert off['autocast_bf16'] == [] and off['compile'] == []
    assert off['encoder_activation_checkpointing'] == DEFAULTS['encoder_activation_checkpointing']
    assert speed_options({'speed': {'autocast_bf16': ['encoder']}})['compile'] == []


@pytest.mark.parametrize('section', [{'compile_mode': 'x'}, {'autocast_bf16': ['heads']},
                                     {'compile': ['decoder']}])
def test_unknown_keys_and_parts_raise(section):
    with pytest.raises(SystemExit):
        speed_options({'speed': section})


def test_moe_lists_both_decoders_and_cpu_skips_by_name():
    torch.manual_seed(0)
    moe = build_model({**BOX, 'set_decoder': True}, n_keypoints=5)
    plain = build_model(BOX, n_keypoints=5)
    assert len(decoder_blocks(moe)) == 2 * len(decoder_blocks(plain)) > 0
    keys = set(moe.state_dict())
    info = apply_training_speedups(moe, {'speed': {'encoder_activation_checkpointing': False,
                                              'autocast_bf16': ['encoder', 'decoder'],
                                              'compile': ['encoder']}},
                                   'cpu')
    assert info['autocast_bf16'] == [] and info['compile'] == []
    assert 'autocast_bf16_skipped' in info and 'compile_skipped' in info
    assert moe.scene_encoder.encoder.use_activation_checkpointing is False
    assert info['encoder_activation_checkpointing'] is False
    assert set(moe.state_dict()) == keys


def test_selective_checkpoint_matches_eager_and_skips_frozen_blocks(monkeypatch):
    """Checkpointing only trainable blocks gives the same grads as no patch, and a frozen block
    with a grad-free input is never checkpointed."""
    from tailcyclenet.pose import speed as S
    torch.manual_seed(0)
    blk = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.GELU())
    calls = []
    real = S.checkpoint
    monkeypatch.setattr(S, 'checkpoint', lambda *a, **k: calls.append(1) or real(*a, **k))
    x = torch.randn(3, 4)
    blk.requires_grad_(False)
    assert calls == [] and not S._block_forward(blk, blk.forward, True, x).requires_grad
    blk.requires_grad_(True)
    blk(x).sum().backward()
    ref = [p.grad.clone() for p in blk.parameters()]
    blk.zero_grad()
    S._block_forward(blk, blk.forward, True, x).sum().backward()
    assert calls == [1]
    for p, g in zip(blk.parameters(), ref):
        torch.testing.assert_close(p.grad, g, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_patches_keep_state_dict_keys_on_cuda():
    torch.manual_seed(0)
    moe = build_model({**BOX, 'set_decoder': True}, n_keypoints=5).cuda()
    keys = set(moe.state_dict())
    info = apply_training_speedups(moe, {'speed': {'autocast_bf16': ['encoder', 'decoder']}}, 'cuda')
    assert info['autocast_bf16'] == ['decoder', 'encoder']
    assert set(moe.state_dict()) == keys


def test_checkpointing_auto_and_switch(monkeypatch):
    """`"auto"` is a valid mode (bad values raise), is off on CPU, and `enable_checkpointing`
    flips the patched blocks' shared switch exactly once."""
    from tailcyclenet.pose import speed as S
    with pytest.raises(SystemExit):
        speed_options({'speed': {'encoder_activation_checkpointing': 'yes'}})
    assert DEFAULTS['encoder_activation_checkpointing'] == 'auto'
    torch.manual_seed(0)
    moe = build_model({**BOX, 'set_decoder': True}, n_keypoints=5)
    info = apply_training_speedups(moe, {}, 'cpu')
    assert info['encoder_activation_checkpointing'] is False
    assert info['encoder_activation_checkpointing_mode'] == 'auto'
    assert S.enable_checkpointing(moe) is True and S.enable_checkpointing(moe) is False
    blk = moe.scene_encoder.encoder.blocks[0]
    assert bool(blk.forward.args[2]) is True


def test_auto_rule_and_native_bf16(monkeypatch):
    """`"auto"` checkpoints under AUTO_CKPT_MIN_GB; bf16 needs capability 8.0+, compile 7.0+."""
    from tailcyclenet.pose import speed as S

    class Props:
        total_memory = 24 * 2 ** 30
    monkeypatch.setattr(S, '_capability', lambda d: (7, 5))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda i: Props)
    assert S._auto_checkpointing('cuda') is True
    Props.total_memory = 48 * 2 ** 30
    assert S._auto_checkpointing('cuda') is False
    monkeypatch.setattr(S, 'patch_encoder_blocks', lambda *a: None)
    monkeypatch.setattr(S, '_wrap_autocast', lambda m: None)
    monkeypatch.setattr(torch.backends.cuda, 'enable_cudnn_sdp', lambda on: None)
    moe = build_model({**BOX, 'set_decoder': True}, n_keypoints=5)
    info = apply_training_speedups(moe, {'speed': {'autocast_bf16': ['encoder', 'decoder'],
                                                       'compile': ['encoder']}}, 'cuda')
    assert info['autocast_bf16'] == [] and 'capability 7.5' in info['autocast_bf16_skipped']
    assert info['compile'] == ['encoder']
    monkeypatch.setattr(S, '_capability', lambda d: (6, 1))
    info = apply_training_speedups(moe, {'speed': {'autocast_bf16': ['encoder', 'decoder'],
                                                       'compile': ['encoder']}}, 'cuda')
    assert info['compile'] == [] and 'capability 6.1' in info['compile_skipped']


def test_oom_retry_turns_checkpointing_on_once():
    """An OOM in forward/backward under "auto" flips the switch, clears grads and retries once; a
    second OOM (switch already on) raises."""
    from types import SimpleNamespace

    from tailcyclenet.pose import train as T
    calls, flips = [], []
    loop = SimpleNamespace(oom_fallback=True, raw=None, it=7, loss_fn=None,
                           opt=SimpleNamespace(zero_grad=lambda set_to_none: calls.append('zero')),
                           fabric=SimpleNamespace(print=lambda *a, **k: None),
                           record=lambda rec: calls.append(rec))

    def fb(batch):
        calls.append('fb')
        if len([c for c in calls if c == 'fb']) == 1:
            raise torch.OutOfMemoryError('boom')
        return 'ok'
    loop._forward_backward = fb
    orig = T.enable_checkpointing, T.drain_smoothness
    T.enable_checkpointing = lambda raw: not flips and (flips.append(1) or True)
    T.drain_smoothness = lambda fn: {}
    try:
        assert T.StepLoop._oom_guarded(loop, None) == 'ok'
        assert flips == [1] and calls.count('fb') == 2 and 'zero' in calls
        calls.clear()
        with pytest.raises(torch.OutOfMemoryError):
            T.StepLoop._oom_guarded(loop, None)
    finally:
        T.enable_checkpointing, T.drain_smoothness = orig


def test_defaults_preserve_fp32_forward_and_backward(monkeypatch):
    """Even on native-bf16 CUDA, defaults must not quantize or compile pose blocks.

    Exercise the patch decision on CPU so this regression runs without a GPU.
    Explicit reduced-precision opt-ins are tested separately.
    """
    from tailcyclenet.pose import speed as S
    monkeypatch.setattr(S, '_capability', lambda _: (8, 9))
    monkeypatch.setattr(S, '_auto_checkpointing', lambda _: False)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda **_: True)

    def forbidden(*args, **kwargs):
        pytest.fail('default pose training must remain fp32 eager')

    monkeypatch.setattr(S, '_wrap_autocast', forbidden)
    monkeypatch.setattr(torch, 'compile', forbidden)
    torch.manual_seed(19)
    model = build_model(BOX, n_keypoints=5)
    block = decoder_blocks(model)[-1]
    # Decoder MLPs accept the feature tensor directly.
    width = next(p for p in block.parameters() if p.ndim == 2).shape[1]
    x = torch.randn(2, 3, width, requires_grad=True)
    torch.manual_seed(20)
    before = block(x)
    grad_before = torch.autograd.grad(before.square().mean(), x)[0]
    info = apply_training_speedups(model, {}, 'cuda')
    torch.manual_seed(20)
    after = block(x)
    grad_after = torch.autograd.grad(after.square().mean(), x)[0]
    assert info['autocast_bf16'] == [] and info['compile'] == []
    assert after.dtype == torch.float32
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    torch.testing.assert_close(grad_after, grad_before, rtol=0, atol=0)


class _Enc(torch.nn.Module):
    """A stand-in encoder: `blocks` of plain MLPs, no scene wrapper needed."""

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.GELU(), torch.nn.Linear(8, 8)) for _ in range(2))


@pytest.mark.slow
def test_compiled_blocks_train_after_staged_unfreeze():
    """torch.compile does not guard on `requires_grad`: a block compiled while frozen would stay
    gradient-free after the staged unfreeze (the old compile default never trained the last 8
    encoder blocks). `reset_compiled` must restore the graph."""
    torch._dynamo.reset()
    enc = _Enc()
    model = torch.nn.Module()
    model.scene_encoder = torch.nn.Module()
    model.scene_encoder.encoder = enc
    for p in enc.parameters():
        p.requires_grad_(False)
    patch_encoder_blocks(enc, True, False)
    x = torch.randn(4, 8)
    for blk in enc.blocks:
        blk(x)                                     # compiled while frozen
    for p in enc.parameters():
        p.requires_grad_(True)
    assert reset_compiled(model) is True
    out = x
    for blk in enc.blocks:
        out = blk(out)
    assert out.requires_grad
    out.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())
    assert reset_compiled(torch.nn.Module()) is False   # nothing compiled -> nothing to reset
