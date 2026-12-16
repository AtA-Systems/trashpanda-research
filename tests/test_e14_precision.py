import numpy as np
import pytest

from scripts import e14_precision as p

pytestmark = pytest.mark.unit


def test_seed_only_reference_and_multiplicity():
    assert p.t_critical(4, 1)*2/np.sqrt(5) == pytest.approx(2.483328, abs=1e-5)
    assert p.t_critical(1, 1) == pytest.approx(12.706205, abs=1e-6)
    assert p.t_critical(9) > p.t_critical(9, 1)
    assert p.fallback(5, 256) > p.fallback(10, 256) > p.fallback(10, 512)


def test_task_stratification_and_decision_edges():
    x = np.zeros((5, 2, 4, 1, 6))
    x[:, 0] = 10
    x[:, 1] = -4
    blocks, world, se = p.components(x)
    assert (blocks == 3).all() and not world.any() and not se.any()
    assert (p.decisions(p.MARGIN-1, 1) == 'competitive').all()
    assert (p.decisions(p.MARGIN+1, 1) == 'inconclusive').all()
    assert (p.decisions(p.MARGIN+1.01, 1) == 'inferior').all()


def test_crossed_matches_literal_resampling():
    x = np.random.default_rng(9).normal(size=(7, 2, 11, 2, 6))
    draws = 99
    rng = np.random.default_rng(23)
    seeds = rng.multinomial(7, np.full(7, 1/7), size=draws)
    worlds = rng.multinomial(11, np.full(11, 1/11), size=(draws, 2))
    means, maxima = [], []
    center = x.mean(axis=(0, 1, 2))
    for seed, pair in zip(seeds, worlds):
        expanded = np.stack([np.repeat(x[:, t], weights, axis=1)
                             for t, weights in enumerate(pair)], axis=1)
        means.append(expanded.mean(axis=(0, 1, 2)))
        blocks, _, se = p.components(np.repeat(expanded, seed, axis=0))
        maxima.append((abs(blocks.mean(axis=0)-center)/se).max(axis=-1))
    h, used, cond = p.bootstrap(x, np.random.default_rng(23), draws)
    assert used.all()
    np.testing.assert_allclose(cond, np.std(means, axis=0, ddof=1))
    np.testing.assert_allclose(h, np.sort(maxima, axis=0)[94, :, None]*p.components(x)[2])


def test_zero_discordance_cannot_pass_even_one_degenerate_member():
    rng = np.random.default_rng(41)
    x, _ = p.panel(rng, 'moderate', 5, 64, 2)
    x[..., 0, 0] = 0
    h, used, _ = p.bootstrap(x, rng, 300)
    assert not used[0] and (h[0] == p.fallback(5, 64)).all()
    assert (p.truth('rare_failure') > p.MARGIN).all()
    for case in ('identical', 'rare_failure'):
        row = p.simulate(case, 5, 32, 12, 39, 8)
        assert row['bootstrap_fallbacks'] > 0
        for method in row['methods'].values():
            assert method['family_coverage'] == 1 and method['six_pass'] == 0


def test_repeatable_and_independent_of_bootstrap_budget():
    a = p.simulate('conservative', 5, 32, 8, 29, 81)
    assert a == p.simulate('conservative', 5, 32, 8, 29, 81)
    b = p.simulate('conservative', 5, 32, 8, 0, 81)
    assert a['methods']['bonf_t'] == b['methods']['bonf_t']
