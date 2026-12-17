"""The Newton-Schulz step count is a config knob: default 4 unless `muon_ns_steps` says otherwise
(torch's own default is 5), validated, and it changes the Muon update (a math change, not an equivalent speedup)."""
import copy

import pytest
import torch

from tailcyclenet.pose.optim import KNOWN_OPTIMIZER_KEYS, build_muon
from tests.helpers import Tiny, _optim_cfg


def _torch_muon(opt):
    """The inner torch Muon: the schedule-free wrapper keeps it as `.base`."""
    inner = opt.opt_muon
    return getattr(inner, 'base', inner)


def test_ns_steps_is_a_known_optimizer_key():
    assert 'muon_ns_steps' in KNOWN_OPTIMIZER_KEYS


@pytest.mark.parametrize('sf', [True, False])
def test_ns_steps_defaults_to_four(sf):
    opt = build_muon(Tiny(), fresh=set(), cfg=_optim_cfg(muon_schedulefree=sf))
    assert _torch_muon(opt).defaults['ns_steps'] == 4


@pytest.mark.parametrize('sf', [True, False])
def test_ns_steps_is_read_from_config(sf):
    opt = build_muon(Tiny(), fresh=set(), cfg=_optim_cfg(muon_schedulefree=sf, muon_ns_steps=5))
    assert _torch_muon(opt).defaults['ns_steps'] == 5


def test_ns_steps_below_one_is_refused():
    with pytest.raises(ValueError, match='muon_ns_steps'):
        build_muon(Tiny(), fresh=set(), cfg=_optim_cfg(muon_ns_steps=0))


def test_fewer_ns_steps_changes_the_update_on_the_same_gradients():
    """Same model, same gradients, same schedule: 3 Newton-Schulz steps must move the weights
    differently from the default 5 (otherwise the knob is not wired through)."""
    torch.manual_seed(0)
    m5 = Tiny()
    m3 = copy.deepcopy(m5)
    opt5 = build_muon(m5, fresh=set(), cfg=_optim_cfg(muon_ns_steps=5))
    opt3 = build_muon(m3, fresh=set(), cfg=_optim_cfg(muon_ns_steps=3))
    opt5.train()
    opt3.train()
    grads = {}
    for name, p in m5.named_parameters():
        if p.requires_grad and p.ndim == 2:
            grads[name] = torch.randn_like(p)
    for m, opt in ((m5, opt5), (m3, opt3)):
        for name, p in m.named_parameters():
            if name in grads:
                p.grad = grads[name].clone()
        opt.step()
    moved = [not torch.allclose(p5, p3) for (_, p5), (_, p3)
             in zip(m5.named_parameters(), m3.named_parameters()) if p5.ndim == 2]
    assert moved and any(moved)
