import json
import numpy as np
import pandas as pd
import pytest

from da_diagnostics import check_dataset, compare, coverage_nominal, decide, from_arrays, summarise
from da_diagnostics.cli import main
from da_diagnostics.identifiability import analyse
from da_diagnostics.toy import run_esmda


def status(rows):
    return {r['check']: r['status'] for r in rows}


def test_healthy_run_passes():
    ds, truth = run_esmda(seed=1)
    rows = check_dataset(ds, truth=truth)
    assert summarise(rows) != 'FAIL', rows
    assert status(rows)['update_reaches'] == 'PASS'


def test_frozen_predictions_fail():
    ds, _ = run_esmda(frozen=True)
    assert status(check_dataset(ds))['update_reaches'] == 'FAIL'


def test_unestimable_field_gives_misfit_floor():
    ds, _ = run_esmda(field_sigma=0.3)
    assert status(check_dataset(ds))['misfit_level'] in ('WARN', 'FAIL')


def test_tiny_ensemble_and_dead_members():
    assert status(check_dataset(run_esmda(n_ens=6, n_par=3)[0]))['members_vs_params'] != 'PASS'
    assert status(check_dataset(run_esmda(n_ens=20, n_dead=12)[0]))['valid_members'] in ('WARN', 'FAIL')


def test_identical_files_fail_and_different_pass():
    ds, _ = run_esmda()
    assert status(check_dataset(ds, hashes=['a'] * 4))['soil_files'] == 'FAIL'
    assert status(check_dataset(ds, hashes=list('abcd')))['soil_files'] == 'PASS'


def test_contract_validation():
    with pytest.raises(ValueError):
        from_arrays({})
    with pytest.raises(ValueError):
        from_arrays({'a': np.ones((2, 3)), 'b': np.ones((2, 4))})
    with pytest.raises(ValueError):
        from_arrays({'a': np.ones((2, 3))}, prediction=np.ones((2, 5, 4)))


def test_decide_rules():
    assert decide(pd.Series([-1.0, -1.1, -0.9]), min_seeds=3)[0] == 'better'
    assert decide(pd.Series([-1.0, 0.2, -0.9]), min_seeds=3)[0] == 'inconclusive'      # sign differs in one seed
    assert decide(pd.Series([-1.0, -1.1]), min_seeds=3)[0] == 'inconclusive'           # too few seeds
    assert decide(pd.Series([1.0, 1.1, 0.9]), min_seeds=3)[0] == 'worse'
    assert decide(pd.Series([-0.01, -0.01, -0.01]), min_seeds=3, min_effect=0.1)[0] == 'inconclusive'


def test_compare_field_vs_nofield():
    rows = [dict(variant=v, seed=s, scenario='t', misfit=float(run_esmda(seed=s, field_sigma=f)[0]['misfit'].values[-1]))
            for s in range(3) for v, f in (('field', 0.2), ('nofield', 0.0))]
    assert compare(pd.DataFrame(rows), 'misfit', 'closer', 'variant', 'field', 'nofield', target=1.0)[0] == 'better'


def test_coverage_nominal_increases_with_n():
    assert 0 < coverage_nominal(8) < coverage_nominal(64) <= 1


def test_identifiability_strong_vs_weak():
    rng = np.random.default_rng(0)
    prior = rng.normal(size=(64, 2))
    G = rng.normal(size=(80, 2)); G[:, 1] *= 0.001
    out = analyse(prior, G @ prior.T, 0.05, names=['p0', 'p1'], log_prefixes=(), verbose=False)
    assert out['names'] == ['p0', 'p1']


def test_cli_roundtrip(tmp_path, capsys):
    ds, truth = run_esmda(frozen=True)
    p = tmp_path / 'r_params.nc'
    ds.to_netcdf(p)
    assert main([str(p)]) == 1                                  # FAIL -> exit 1
    assert json.load(open(tmp_path / 'r_params_checks.json'))['summary'] == 'FAIL'
    ds2, truth2 = run_esmda(seed=2)
    ds2.to_netcdf(tmp_path / 'ok_params.nc')
    assert main([str(tmp_path / 'ok_params.nc'), '--truth', ','.join(f'{k}={v}' for k, v in truth2.items())]) in (0,)


def test_identifiability_log_prefixes_reach_null_runs():
    """Regression: the shuffled-member null calibration must use the same log_prefixes (negative values would give NaN)."""
    rng = np.random.default_rng(0)
    prior = rng.normal(size=(40, 2))                      # negative values: cannot be log10-ed
    G = rng.normal(size=(60, 2))
    out = analyse(prior, G @ prior.T, 0.05, names=['Ks0', 'Ks1'], log_prefixes=(), verbose=False)
    assert np.all(np.isfinite(out['noise only']['null_ratio']))


def test_holdout_check_levels():
    import xarray as xr
    ds, _ = run_esmda(seed=3)
    train = float(ds['misfit'].values[-1])
    for factor, expect in ((1.0, 'PASS'), (2.0, 'WARN'), (5.0, 'FAIL')):
        d = ds.assign(holdout_misfit=(('heldout',), np.full(3, train * factor)), holdout_time=(('heldout',), np.arange(3.0)))
        assert status(check_dataset(d))['holdout_misfit'] == expect
    assert 'holdout_misfit' not in status(check_dataset(ds))              # no validation period -> no check
