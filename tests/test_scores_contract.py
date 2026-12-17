import numpy as np
import pandas as pd
import pytest

from da_diagnostics import coverage_nominal
from da_diagnostics.contract import from_cycles
from da_diagnostics.scores import (align_on_time, crps_ensemble, ensemble_scores, split_means, spread_skill_target,
                                   summarize_run)


def test_crps_matches_the_pairwise_definition():
    rng = np.random.default_rng(0)
    ens, y = rng.normal(size=(2, 7, 3)), rng.normal(size=(2, 3))
    brute = np.abs(ens - y[:, None, :]).mean(1) - 0.5 * np.abs(ens[:, :, None, :] - ens[:, None, :, :]).mean((1, 2))
    assert np.allclose(crps_ensemble(ens, y), brute)


def test_crps_ignores_nan_members():
    rng = np.random.default_rng(1)
    ens, y = rng.normal(size=(1, 5, 2)), rng.normal(size=(1, 2))
    with_nan = np.concatenate([ens, np.full((1, 2, 2), np.nan)], axis=1)
    assert np.allclose(crps_ensemble(with_nan, y), crps_ensemble(ens, y))


@pytest.mark.parametrize('n', [16, 32, 64])
def test_calibrated_ensemble_reaches_the_nominal_coverage_and_spread_skill(n):
    rng = np.random.default_rng(n)
    e = rng.standard_normal((40, n + 1, 400))                   # truth exchangeable with the members
    s = ensemble_scores(e[:, 1:, :], e[:, 0, :]).mean()
    assert abs(s['coverage'] - coverage_nominal(n)) < 0.02
    assert abs(s['spread_skill'] - spread_skill_target(n)) < 0.03


def test_narrow_and_biased_ensembles_are_flagged_by_the_scores():
    rng = np.random.default_rng(2)
    y = rng.standard_normal((20, 300))
    narrow = ensemble_scores(y[:, None, :] + 0.3 * rng.standard_normal((20, 32, 300)) + rng.standard_normal((20, 1, 300)), y).mean()
    biased = ensemble_scores(y[:, None, :] + 1.5 + rng.standard_normal((20, 32, 300)), y).mean()
    assert narrow['coverage'] < 0.5 and narrow['spread_skill'] < 0.5
    assert biased['coverage'] < 0.7 and biased['bias'] > 1.0


def test_shapes_are_checked():
    with pytest.raises(ValueError):
        ensemble_scores(np.zeros((2, 3, 4)), np.zeros((2, 5)))


def _sc(t, rmse):
    return pd.DataFrame(dict(rmse=rmse, bias=0.0, spread_skill=1.0, coverage=0.8, crps=0.1), index=pd.Index(np.asarray(t, float)))


def test_open_loop_is_matched_by_time_not_position():
    t_da = [0, 24, 48, 72]
    ol = _sc([24, 48, 72, 96, 120], [0.2, 0.3, 0.4, 0.5, 0.6])           # longer run, different first time
    r = summarize_run(_sc(t_da, 0.05), ol, 0.0, t_da)
    assert np.isclose(r['rmse_ol'], 0.3) and np.isclose(r['skill_vs_ol'], 1 - 0.05 / 0.3)
    assert np.isnan(align_on_time(ol, [1000.0])['rmse'].iloc[0])


def test_split_means():
    sc = _sc([1, 2, 3, 4], [1.0, 1.0, 3.0, 3.0])
    out = split_means(sc, 2.5)
    assert out['rmse_train'] == 1.0 and out['rmse_val'] == 3.0
    assert np.isnan(split_means(sc, 10.0)['rmse_val'])


def test_from_cycles_layout_and_validation():
    f = np.zeros((3, 4, 5))
    f[1, 0, 2] = np.nan
    ds = from_cycles(f, f + 1, time=[0, 1, 2], parent=np.tile(np.arange(5), (3, 1)), params={'k': np.ones((3, 5))})
    assert ds['forecast'].dims == ('cycle', 'state', 'member') and ds['is_analysis'].all()
    assert not bool(ds['valid'][1, 2]) and int(ds['valid'].sum()) == 14
    assert 'param_k' in ds and ds['parent'].dtype.kind == 'i'
    assert not from_cycles(f)['is_analysis'].any()
    with pytest.raises(ValueError):
        from_cycles(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        from_cycles(f, np.zeros((3, 4, 6)))
    with pytest.raises(ValueError):
        from_cycles(f, weights=np.ones((3, 4)))
