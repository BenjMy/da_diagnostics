import numpy as np
import pandas as pd
import pytest

from da_diagnostics.compare import accept_within_spread
from da_diagnostics.contract import from_cycles
from da_diagnostics.pf import genealogy, genealogy_ds, n_eff, parents_from_states, plot_genealogy
from da_diagnostics.prior import finite_n_offset, finite_n_table, offset_in_sigma, prior_offset_row, sample_prior


def _resampling_run(n=8, n_state=5, n_cycles=6, seed=0, keep=None):
    """States copied from known parents (no jitter), as a PF without state jitter does."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_state, n))
    cycles, pars = [], {}
    for c in range(n_cycles):
        fc = x + 0.1 * rng.normal(size=x.shape)                       # forecast: members move apart again
        par = rng.integers(0, n, n) if keep is None else np.sort(rng.choice(keep, n))
        an = fc[:, par]
        cycles.append((c, fc, an, True))
        pars[c] = par
        x = an
    return cycles, pars


def test_known_genealogy_is_recovered_exactly():
    cycles, pars = _resampling_run()
    for c, fc, an, _ in cycles:
        par, err, _ = parents_from_states(fc, an)
        assert np.array_equal(par, pars[c]) and err == 0.0
    df_rec, v_rec = genealogy(cycles)
    df_true, v_true = genealogy(cycles, parents=pars)
    assert df_rec['n_founders'].tolist() == df_true['n_founders'].tolist()
    assert v_rec == v_true


def test_collapse_to_two_founders_is_inbreeding_and_no_resampling_is_not():
    cycles, _ = _resampling_run(n=16, n_cycles=4, keep=[3, 11])
    _, v = genealogy(cycles)
    assert v['final_founders'] <= 2 and v['inbreeding']
    rng = np.random.default_rng(1)
    plain = [(c, f, f, True) for c, f in enumerate(rng.normal(size=(3, 4, 16)))]
    df, v = genealogy(plain)
    assert not v['inbreeding'] and v['resampled_cycles'] == 0 and df['n_founders'].iloc[-1] == 16


def test_statestore_tuples_and_cycles_without_analysis():
    cycles, _ = _resampling_run(n_cycles=3)
    five = [(c, f, a, np.zeros(f.shape[1], bool), c != 1) for c, f, a, _ in cycles]
    df, v = genealogy(five)
    assert list(df['cycle']) == [0, 2] and v['n_analysis_cycles'] == 2


def test_genealogy_from_the_contract_uses_stored_parents_and_weights(tmp_path):
    cycles, pars = _resampling_run(n=8, n_cycles=4)
    f = np.stack([c[1] for c in cycles]); a = np.stack([c[2] for c in cycles])
    w = np.full((4, 8), 1 / 8); w[3] = [1, 0, 0, 0, 0, 0, 0, 0]
    ds = from_cycles(f, a, parent=np.stack([pars[c] for c in range(4)]), weights=w)
    df, v = genealogy_ds(ds)
    assert v == genealogy(cycles)[1]
    assert np.allclose(df['n_eff'], [8, 8, 8, 1])
    assert plot_genealogy(df, 8, str(tmp_path / 'g.png'))


def test_n_eff():
    assert np.isclose(n_eff(np.ones(10)), 10) and np.isclose(n_eff([1, 0, 0]), 1)
    assert np.allclose(n_eff(np.ones((2, 4))), [4, 4])


def test_truncated_normal_prior_is_off_centre_on_the_physical_scale_only():
    x = sample_prior('normal', 1.0, 1.0, lo=0.01, n=100_000)
    assert 1.2 < x.mean() < 1.4                                         # truncation moves the mean (Ks: x ~1.29)
    ln = sample_prior('lognormal', 2.0, 0.5, n=100_000)
    assert abs(np.median(ln) / 2.0 - 1) < 0.02 and abs(offset_in_sigma(ln, 2.0, scale='log')) < 0.02
    assert abs(sample_prior('lognormal', 2.0, 0.5, n=100_000, lognormal_center='mean').mean() / 2.0 - 1) < 0.02
    u = sample_prior('uniform', 0.0, 1.0, n=100_000)
    assert abs(u.std() - 1) < 0.01
    assert np.all(sample_prior('normal', 5.0, 0.0, hi=3.0, n=3) == 3.0)


def test_scalar_prior_for_a_layered_truth_is_flagged():
    x = sample_prior('normal', -1.5, 0.5, lo=-5, hi=-0.05, n=100_000)
    r = prior_offset_row('ic', -2.4, -1.5, 0.5, x, tol=0.2, case='NC', group=0)
    assert r['flag'] and 1.6 < r['bias_sigma'] < 2.0 and r['case'] == 'NC'


def test_finite_n_noise_floor():
    e, b = finite_n_offset([16, 32, 64])
    assert np.allclose(e, [0.199, 0.141, 0.0997], atol=1e-3) and np.allclose(b, [0.49, 0.346, 0.245], atol=1e-3)
    t = finite_n_table([16], [2])
    assert len(t) == 2 and np.isclose(t['expected_abs_sigma'].iloc[1], 0.564, atol=1e-3)


def test_accept_within_spread():
    base = pd.DataFrame(dict(da='enkf', seed=[1, 2, 3], rmse=[1.0, 1.1, 0.9]))
    assert accept_within_spread(base, base.assign(rmse=1.05), ['rmse'], keys=['da'])[0]
    ok, tab = accept_within_spread(base, base.assign(rmse=2.0), ['rmse'], keys=['da'])
    assert not ok and tab['limit'].iloc[0] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        accept_within_spread(base.iloc[:1], base, ['rmse'], keys=['da'])
