"""The pose-encoder ladder: every `video_encoder_arch` builds, and an EMPTY init is truly random.

"Empty init" is `video_encoder_pretrained = false` (checkpoint_path = "" is the separate, decoder-side
switch): nothing may be read from disk or the hub, the weights are not the pretrained ones, and the
draw is a pure function of the torch seed. The DINOv3 / RTMPose weights are licence-gated or
downloaded, so "pretrained" here is a stand-in checkpoint of the right layout written to tmp_path.
"""
import re

import pytest
import torch

from tailcyclenet.pose import encoders as E
from tailcyclenet.pose.model import build_model
from tests.helpers import SMALL

ALT = ('resnet50', 'cspnext-m', 'dinov3-image', 'dinov3-video', 'vjepa2-orig')


def _state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _build(arch, pretrained=False, weights='', seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    return E.build_scene_encoder(arch, 'base', pretrained, weights)


@pytest.fixture
def no_weights(monkeypatch):
    """Any attempt to read pretrained weights (path lookup, torch.load, hub, download) fails."""
    def boom(*a, **k):
        raise AssertionError('pretrained weights were touched during a random init')
    monkeypatch.setattr(E, 'resolve_weights', boom)
    monkeypatch.setattr(E, '_download', boom)
    monkeypatch.setattr(torch, 'load', boom)
    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', boom)
    monkeypatch.setattr(torch.hub, 'download_url_to_file', boom)


def _stand_in_checkpoint(arch, tmp_path, seed=1234):
    """A checkpoint in `arch`'s upstream layout, with weights unlike the seed-0 random draw."""
    torch.manual_seed(seed)
    path = tmp_path / f'{arch}.pth'
    if arch == 'resnet50':
        import torchvision
        torch.save(torchvision.models.resnet50(weights=None).state_dict(), path)
    elif arch == 'vjepa2-orig':   # the V-JEPA 2 layout: module.backbone.* under 'encoder', no 2.1 extras
        enc = E.build_scene_encoder(arch, 'base', False)
        sd = {f'module.backbone.{k}': v for k, v in enc.state_dict().items() if not k.startswith('norms_block.')}
        sd.update({f'module.backbone.norm.{k}': enc.state_dict()[f'norms_block.3.{k}'] + 1
                   for k in ('weight', 'bias')})
        torch.save({'encoder': sd}, path)
    elif arch == 'cspnext-m':
        enc = E.CSPNeXtEncoder()
        torch.save({'state_dict': {f'backbone.{k}': v for k, v in enc.state_dict().items()}}, path)
    else:  # both DINOv3 variants read the native 2-D checkpoint
        enc = E.build_scene_encoder('dinov3-image', 'base', False)
        torch.save({k: v for k, v in enc.state_dict().items()
                    if not k.startswith('level_norms.') and k != 'temporal_embed'}, path)
    return path


@pytest.mark.parametrize('arch', ALT)
def test_random_init_reads_no_weights(arch, no_weights):
    enc = _build(arch, pretrained=False)
    assert sum(p.numel() for p in enc.parameters()) > 1e6
    assert all(torch.isfinite(p).all() for p in enc.parameters())


@pytest.mark.parametrize('arch', ALT)
def test_random_init_differs_from_pretrained(arch, tmp_path):
    ckpt = _stand_in_checkpoint(arch, tmp_path)
    loaded = _build(arch, pretrained=True, weights=str(ckpt), seed=0)
    rand = _build(arch, pretrained=False, seed=0)
    a, b = _state(loaded), _state(rand)
    assert not _same(a, b)
    big = [k for k, v in a.items() if v.ndim >= 2 and v.is_floating_point()
           and not k.startswith('level_norms.') and k != 'mask_token']   # mask_token: zeros buffer
    assert big
    differ = [k for k in big if not torch.equal(a[k], b[k])]
    assert len(differ) == len(big), f'random init kept pretrained tensors: {set(big) - set(differ)}'


@pytest.mark.parametrize('arch', ALT)
def test_random_init_is_seeded(arch):
    a, b, c = (_state(_build(arch, seed=s)) for s in (7, 7, 8))
    assert _same(a, b), 'the same seed must give the same weights'
    assert not _same(a, c), 'a different seed must give different weights'


@pytest.mark.parametrize('arch', ALT)
def test_pretrained_load_is_exact_and_random_is_not_a_noop(arch, tmp_path):
    """The stand-in checkpoint's backbone tensors land in the encoder unchanged."""
    ckpt = _stand_in_checkpoint(arch, tmp_path)
    loaded = _state(_build(arch, pretrained=True, weights=str(ckpt)))
    raw = torch.load(ckpt, map_location='cpu', weights_only=False)
    raw = raw['encoder'] if arch == 'vjepa2-orig' else raw.get('state_dict', raw)
    n = 0
    for k, v in raw.items():
        k = k.replace('module.', '').replace('backbone.', '')
        if arch == 'resnet50':   # torchvision names -> the encoder's stem.N / layers.N-1
            k = (k.replace('conv1.', 'stem.0.', 1).replace('bn1.', 'stem.1.', 1) if
                 k.startswith(('conv1.', 'bn1.')) else
                 re.sub(r'^layer(\d)\.', lambda m: f'layers.{int(m.group(1)) - 1}.', k))
        if k in loaded and v.shape == loaded[k].shape and v.is_floating_point():
            torch.testing.assert_close(loaded[k], v, rtol=0, atol=0)
            n += 1
    assert n > 10
    if arch == 'vjepa2-orig':   # the checkpoint's final norm lands on the last hierarchical norm
        torch.testing.assert_close(loaded['norms_block.3.bias'], raw['module.backbone.norm.bias'], rtol=0, atol=0)


def test_vjepa2_orig_rejects_a_checkpoint_that_does_not_fit(tmp_path):
    enc = E.build_scene_encoder('vjepa2-orig', 'base', False)
    sd = {f'module.backbone.{k}': v for k, v in enc.state_dict().items()
          if k != 'blocks.0.attn.qkv.bias' and not k.startswith('norms_block.')}
    sd.update({f'module.backbone.norm.{k}': torch.zeros(768) for k in ('weight', 'bias')})
    torch.save({'encoder': sd}, tmp_path / 'bad.pt')
    with pytest.raises(RuntimeError, match='mismatch'):
        E.build_vjepa2_orig('base', True, str(tmp_path / 'bad.pt'))


def test_unknown_arch_and_missing_weights_are_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='video_encoder_arch'):
        E.build_scene_encoder('nope')
    monkeypatch.setenv('RESNET50_WEIGHTS', str(tmp_path / 'absent.pth'))
    monkeypatch.setattr(E, '_download', lambda *a, **k: (_ for _ in ()).throw(OSError('offline')))
    with pytest.raises((FileNotFoundError, OSError)):
        E.build_scene_encoder('resnet50', pretrained=True)


# ---------------------------------------------------------------------------------- full model

def _model(arch, **over):
    cfg = {**SMALL, 'video_encoder_arch': arch, 'video_encoder_pretrained': False,
           'video_encoder_hierarchical': arch in ('vjepa2', 'vjepa2-orig', 'dinov3-image', 'dinov3-video'),
           'video_encoder_requires_grad': True, 'query_encoder': 'wide', **over}
    return build_model(cfg, n_keypoints=4)


@pytest.mark.parametrize('arch', ('vjepa2',) + ALT)
def test_model_builds_encodes_and_trains_the_encoder(arch, no_weights):
    torch.manual_seed(0)
    model = _model(arch)
    assert model.video_encoder_arch == arch
    views = [torch.randn(1, 4, 3, 64, 64) for _ in range(2)]
    scene = model.encode_scene(views)
    assert scene.ndim >= 3 and torch.isfinite(scene).all()
    scene.float().square().mean().backward()
    enc = model.scene_encoder.encoder
    with_grad = [n for n, p in enc.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert len(with_grad) > 5, 'the randomly initialised encoder must receive gradient from step 0'


@pytest.mark.parametrize('arch', ('vjepa2',) + ALT)
def test_model_empty_init_is_seeded(arch, no_weights):
    def enc_state(seed):
        torch.manual_seed(seed)
        return _state(_model(arch).scene_encoder.encoder)
    assert _same(enc_state(3), enc_state(3))
    assert not _same(enc_state(3), enc_state(4))


def test_last_n_zero_means_the_whole_encoder_trains(no_weights):
    model = _model('resnet50', video_encoder_finetune_last_n_layers=0)
    assert model.video_encoder_finetune_last_n_layers is None
    model.scene_encoder.encoder.train()
    assert all(p.requires_grad for p in model.scene_encoder.encoder.parameters())


@pytest.mark.parametrize('arch', ('vjepa2',) + ALT)
def test_staged_unfreeze_releases_the_whole_encoder(arch, no_weights):
    """requires_grad = N (frozen until iteration N) + last_n 0: the whole encoder trains afterwards."""
    model = _model(arch, video_encoder_requires_grad=5, video_encoder_finetune_last_n_layers=0)
    enc = model.scene_encoder.encoder
    model.train()
    assert not any(p.requires_grad for p in enc.parameters())
    assert not model.unfreeze_video_encoder(4)
    assert model.unfreeze_video_encoder(5)
    model.train()
    assert all(p.requires_grad for p in enc.parameters())
    assert all(m.training for m in enc.modules() if isinstance(m, torch.nn.BatchNorm2d))
    scene = model.encode_scene([torch.randn(1, 4, 3, 64, 64) for _ in range(2)])
    scene.float().square().mean().backward()
    assert sum(p.grad is not None for p in enc.parameters()) > 5


def test_vjepa2_stays_the_default_and_other_archs_are_refused_by_name():
    assert build_model({**SMALL, 'video_encoder_pretrained': False}, 4).video_encoder_arch == 'vjepa2'
    with pytest.raises(ValueError, match='video_encoder_arch'):
        _model('resnet18')


@pytest.mark.slow
def test_vjepa2_large_empty_init_is_random(monkeypatch):
    """The shipped ViT-L factory with pretrained=False never touches the hub, and is seeded."""
    from tracktail.model import vjepa2
    calls = []
    fake = {}

    def hub(url, **k):
        calls.append(url)
        return fake

    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', hub)
    probe = 'blocks.0.attn.qkv.weight'

    def draw(seed, pretrained=False):
        torch.manual_seed(seed)
        enc, _ = vjepa2.vjepa2_1_vit_large_384(pretrained=pretrained)
        return enc.state_dict()[probe].clone(), enc.state_dict()['patch_embed.proj.weight'].clone()

    a1, p1 = draw(5)
    a2, p2 = draw(5)
    b, _ = draw(6)
    assert not calls, 'empty init must not fetch the pretrained checkpoint'
    assert torch.equal(a1, a2) and torch.equal(p1, p2)
    assert not torch.equal(a1, b)
    assert a1.std() == pytest.approx(0.02, rel=0.1), 'trunc-normal(0.02), not a pretrained distribution'
    # a stand-in "pretrained" checkpoint is loaded only when asked for, and then differs
    torch.manual_seed(99)
    donor, _ = vjepa2.vjepa2_1_vit_large_384(pretrained=False)
    fake['ema_encoder'] = donor.state_dict()
    c, _ = draw(5, pretrained=True)
    assert calls and torch.equal(c, donor.state_dict()[probe]) and not torch.equal(c, a1)
