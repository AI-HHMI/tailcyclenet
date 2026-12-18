"""`[training].seed = 0` draws a fresh seed per launch (tracktail's convention); others pass through."""
from pathlib import Path

import toml

from tailcyclenet.pose.train import resolve_seed, sampler_generator


def test_nonzero_seed_passes_through():
    assert resolve_seed(23) == 23
    assert resolve_seed('7') == 7


def test_zero_or_unset_draws_a_fresh_valid_seed():
    drawn = {resolve_seed(0) for _ in range(64)} | {resolve_seed(None) for _ in range(64)}
    assert all(1 <= s <= 2 ** 32 - 1 for s in drawn)
    assert len(drawn) > 120  # 128 draws from 2**32 values: collisions are ~1e-6 likely


def test_drawn_seeds_give_different_resume_streams():
    a = sampler_generator(resolve_seed(0), 0, 1, 1000)
    b = sampler_generator(resolve_seed(0), 0, 1, 1000)
    import torch
    assert not torch.equal(torch.randint(0, 10 ** 6, (16,), generator=a),
                           torch.randint(0, 10 ** 6, (16,), generator=b))


def test_base_config_defaults_to_random_seed():
    base = toml.load(Path(__file__).resolve().parents[1] / 'configs' / 'base.toml')
    assert base['training']['seed'] == 0
