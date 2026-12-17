"""Health check of ONE finished ensemble-DA run (PASS / WARN / FAIL), from the dataset layout of `contract.py`.

Each check exists because of a real problem of the pyCATHY twin study:
  valid_members      simulator stalls, bounds reflecting          (members dropped for good at each iteration)
  members_differ     prior members identical                       (the perturbation never reached the model)
  update_reaches     predictions IDENTICAL at every iteration although the parameters changed
                     (= the updates never reach the model: the HC soil-write bug, misfit stuck at 1.208)
  soil_files         member input files byte-identical            (same bug, seen from the files; any input file works)
  misfit_level       final reduced chi-square far from 1          (an unestimable error source, e.g. a random field: floor)
  misfit_trend       misfit flat or rising over the iterations
  collapse           posterior sd / prior sd << 1                 (the sd is then NOT an uncertainty)
  members_vs_params  members < 3 x parameters                     (regressions / identifiability saturated)
  truth_distance     truth (if given) many posterior sd away      (overconfident posterior)
  holdout_misfit     (validation period) chi-square on HELD-OUT data vs the final training chi-square: the fit does not
                     generalise when the ratio is large (overfitting parameters / structural error outside the training window)
Thresholds are the `THRESH` constants: set them from your own runs (they are not a standard).
"""
import glob
import hashlib

import numpy as np
THRESH = dict(valid_warn=0.9, valid_fail=0.5,
              misfit_warn=1.5, misfit_fail=3.0, misfit_rise=1.10,
              holdout_ratio_warn=1.5, holdout_ratio_fail=3.0, collapse_warn=0.05, members_per_param=3.0, truth_sd_warn=3.0, truth_sd_fail=6.0)
SKIP_VARS = ('prediction', 'misfit', 'alpha', 'valid', 'holdout_misfit', 'holdout_time')


def _row(name, status, detail):
    return dict(check=name, status=status, detail=detail)


def check_dataset(ds, truth=None, soil_hashes=None, th=THRESH, hashes=None, hashes_label='soil_files'):
    """Pure function: list of dict(check, status, detail) from an xarray.Dataset in the layout of contract.py.
    hashes: optional list of file hashes, one per member (any member input file); soil_hashes is the old name."""
    soil_hashes = hashes if hashes is not None else soil_hashes
    out = []
    names = [v for v in ds.data_vars if v not in SKIP_VARS and ds[v].dims[:2] == ('iteration', 'member')]
    valid = np.asarray(ds['valid'].values, bool) if 'valid' in ds else np.ones(ds.sizes['member'], bool)
    n_valid, n_all = int(valid.sum()), int(valid.size)
    frac = n_valid / max(n_all, 1)
    out.append(_row('valid_members', 'FAIL' if frac < th['valid_fail'] else 'WARN' if frac < th['valid_warn'] else 'PASS',
                    f'{n_valid}/{n_all} members kept'))

    pred = np.asarray(ds['prediction'].values, float) if 'prediction' in ds else None   # (run, obs, member)
    moved = 0.0                                          # largest relative change of a parameter between prior and posterior
    for n in names:
        a = np.asarray(ds[n].values, float)[:, valid]
        moved = max(moved, float(np.nanmax(np.abs(a[-1] - a[0]) / (np.abs(a[0]) + 1e-300))))
    if pred is not None:
        p0 = pred[0][:, valid] if valid.any() else pred[0]
        spread0 = float(np.nanmean(np.nanstd(p0, axis=1)))
        out.append(_row('members_differ', 'FAIL' if spread0 == 0 else 'PASS', f'prior prediction sd across members {spread0:.3g}'))
        if pred.shape[0] > 1:
            dif = max(float(np.nanmean(np.abs(np.nanmean(pred[k], 1) - np.nanmean(pred[0], 1)))) for k in range(1, pred.shape[0]))
            if dif == 0 and moved > 0:
                out.append(_row('update_reaches', 'FAIL', 'predictions are IDENTICAL at every iteration although the parameters '
                                f'changed (max relative change {moved:.2g}): the updates do not reach the model'))
            else:
                out.append(_row('update_reaches', 'PASS', f'ensemble-mean prediction changes by {dif:.3g}'))

    if 'misfit' in ds:
        m = np.asarray(ds['misfit'].values, float)
        fin = float(m[-1])
        out.append(_row('misfit_level', 'FAIL' if fin > th['misfit_fail'] else 'WARN' if fin > th['misfit_warn'] else 'PASS',
                        f'misfit {np.array2string(m, precision=3)} (reduced chi-square; meaningful when --obs-err = the true noise)'))
        flat = len(m) > 2 and float(np.ptp(m[1:])) < 1e-6 and moved > 0
        rise = len(m) > 2 and m[-1] > th['misfit_rise'] * np.nanmin(m[1:-1])
        out.append(_row('misfit_trend', 'FAIL' if flat else 'WARN' if rise else 'PASS',
                        'flat while the parameters change' if flat else 'last pass worse than the best iteration' if rise
                        else 'decreasing / converged'))

    ratios = {}
    for n in names:
        a = np.asarray(ds[n].values, float)[:, valid]
        s0, s1 = float(np.nanstd(a[0])), float(np.nanstd(a[-1]))
        ratios[n] = s1 / s0 if s0 > 0 else np.nan
    if ratios:
        worst = min(ratios, key=lambda k: ratios[k])
        bad = [k for k, v in ratios.items() if v < th['collapse_warn']]
        out.append(_row('collapse', 'WARN' if bad else 'PASS',
                        f'sd/prior: ' + ', '.join(f'{k} {v:.2f}' for k, v in ratios.items())
                        + (f' -> {bad} collapsed: the posterior sd is not an uncertainty' if bad else '')))
        need = th['members_per_param'] * len(names)
        out.append(_row('members_vs_params', 'WARN' if n_valid < need else 'PASS',
                        f'{n_valid} members for {len(names)} parameters (>= {need:g} wanted for regression / identifiability)'))

    if truth:
        rows, status = [], 'PASS'
        for n, t in truth.items():
            if n not in names:
                continue
            a = np.asarray(ds[n].values, float)[-1][valid]
            sd = float(np.nanstd(a))
            z = (float(np.nanmedian(a)) - t) / sd if sd > 0 else np.inf
            rows.append(f'{n} x{np.nanmedian(a) / t:.2f} ({z:+.1f} sd)')
            if abs(z) > th['truth_sd_fail']:
                status = 'WARN' if status == 'PASS' else status      # information, not a failure of the run
            elif abs(z) > th['truth_sd_warn'] and status == 'PASS':
                status = 'WARN'
        out.append(_row('truth_distance', status, '; '.join(rows)))

    if soil_hashes is not None:
        if len(soil_hashes) < 2:
            out.append(_row(hashes_label, 'WARN', 'fewer than 2 member files found'))
        else:
            same = len(set(soil_hashes)) == 1
            out.append(_row(hashes_label, 'FAIL' if same else 'PASS',
                            'all member files are byte-identical: the perturbation / updates never reached them' if same
                            else f'{len(set(soil_hashes))} different files among {len(soil_hashes)} members'))
    if 'holdout_misfit' in ds:                           # validation period: data the update never saw
        h = np.asarray(ds['holdout_misfit'].values, float)
        train = float(np.asarray(ds['misfit'].values, float)[-1]) if 'misfit' in ds else np.nan
        ratio = float(np.nanmean(h) / train) if np.isfinite(train) and train > 0 else np.nan
        st = 'PASS' if not np.isfinite(ratio) or ratio < th['holdout_ratio_warn'] else 'WARN' if ratio < th['holdout_ratio_fail'] else 'FAIL'
        out.append(_row('holdout_misfit', st, f'held-out chi2 {np.round(h, 2).tolist()} (mean {np.nanmean(h):.3g}) vs final training {train:.3g}: '
                                              f'ratio {ratio:.2f} (warn >= {th["holdout_ratio_warn"]}, fail >= {th["holdout_ratio_fail"]})'))
    return out


def file_hashes(pattern, max_members=8):
    """md5 of the files matching a glob pattern (one per member), e.g. 'run/DA_Ensemble/cathy_*/input/soil'; None if none."""
    files = sorted(glob.glob(pattern))[:max_members]
    return [hashlib.md5(open(f, 'rb').read()).hexdigest() for f in files] if files else None


def summarise(rows):
    """'FAIL' if any check failed, else 'WARN' if any warned, else 'PASS'."""
    return 'FAIL' if any(r['status'] == 'FAIL' for r in rows) else 'WARN' if any(r['status'] == 'WARN' for r in rows) else 'PASS'


def check_cycles(ds, th=None, frac=0.25):
    """Health check of ONE sequential-filter run (layout 2 of contract.py): PASS / WARN / FAIL rows.
      valid_members   members alive at the last cycle
      members_differ  forecast spread of the first cycle > 0
      spread_kept     analysis spread of the last cycle / forecast spread of the first (collapse when << 1)
      inbreeding      (resampling filters) founders left at the end <= frac x N  (pf.genealogy_ds)"""
    from .pf import genealogy_ds
    th = dict(THRESH, **(th or {}))
    out = []
    valid = np.asarray(ds['valid'].values, bool)
    frac_v = valid[-1].mean()
    out.append(_row('valid_members', 'FAIL' if frac_v < th['valid_fail'] else 'WARN' if frac_v < th['valid_warn'] else 'PASS',
                    f'{int(valid[-1].sum())}/{valid.shape[1]} members alive at the last cycle'))
    f, a = np.asarray(ds['forecast'].values, float), np.asarray(ds['analysis'].values, float)
    s0 = float(np.nanmean(np.nanstd(f[0], axis=1)))
    out.append(_row('members_differ', 'FAIL' if s0 == 0 else 'PASS', f'first forecast spread {s0:.3g}'))
    if s0 > 0:
        r = float(np.nanmean(np.nanstd(a[-1], axis=1))) / s0
        out.append(_row('spread_kept', 'WARN' if r < th['collapse_warn'] else 'PASS',
                        f'last analysis spread / first forecast spread {r:.3f}' + (' -> collapsed' if r < th['collapse_warn'] else '')))
    if bool(np.asarray(ds['is_analysis'].values).any()) and ('parent' in ds or 'weights' in ds):
        df, v = genealogy_ds(ds, frac)
        if v['resampled_cycles']:
            out.append(_row('inbreeding', 'WARN' if v['inbreeding'] else 'PASS',
                            f"{v['final_founders']} founder(s) of {v['nens']} left after {v['resampled_cycles']} resampling(s)"
                            + (' -> the ensemble descends from very few prior draws' if v['inbreeding'] else '')))
    return out
