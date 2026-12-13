"""Linear identifiability of the Ks groups from the PRIOR ensemble of an ES-MDA run (no new simulation).

Uses `<run>_params.nc` written by `da_ert_synthetic.py --da-type esmda`:
    Ks0, Ks1, ...    (iteration, member)   iteration 0 = prior draws
    prediction       (run, obs, member)    run 0 = forward model of the prior ensemble (log10 rhoa if the run assimilated log data)
    valid            (member)

For every member the prior draw of log10(Ks) is regressed against the predicted data (ordinary least squares, N members, p groups):
    y_i(m) = y_i0 + sum_k J_ik * (log10 Ks_k(m) - mean_k) + residual_i(m)
J = sensitivity of data i to log10 Ks_k. The data noise is the ERT relative error (log10 units: 0.4343 * err/100).
Gauss-Newton (linear) posterior with prior covariance C0 = cov(log10 Ks) of the ensemble:
    C_post = (C0^-1 + J^T R^-1 J)^-1.
(J is cross-fitted on two halves of the members to avoid a noise bias.)
posterior sd / prior sd close to 1 -> the data do not constrain that parameter; << 1 -> constrained.

Two noise levels are reported: 'noise only' (optimistic: data independent, perfect model) and 'noise + nuisance' (the regression
residual, i.e. the part of the prediction spread NOT explained by Ks (ic draw, other parameters, non-linearity) is added to the noise).

Usage:  python identifiability_from_esmda.py <run>_params.nc [--obs-err 10] [--inflate 1]
"""
import argparse

import numpy as np
import xarray as xr

LOG10E = 0.4342944819


def analyse(ks_prior, pred, sigma, names=None, inflate=1.0, verbose=True, n_null=5, _null=False, log_prefixes=('Ks',)):
    # parameters whose name starts with 'Ks' are taken in log10, the others (VGP: SATCELL_VG, n_VG, thetar_VG) in their own units
    """ks_prior: (N, p) physical Ks; pred: (nobs, N); sigma: float or (nobs,) in the units of pred. Returns dict."""
    ks_prior = np.asarray(ks_prior, float)
    pred = np.asarray(pred, float)
    n, p = ks_prior.shape
    names = list(names or [f'Ks{k}' for k in range(p)])
    x = np.array(ks_prior, float)
    for k, nm in enumerate(names):
        if nm.startswith(tuple(log_prefixes)):
            x[:, k] = np.log10(x[:, k])
    xc = x - x.mean(0)
    yc = pred - pred.mean(1, keepdims=True)                      # (nobs, N)
    beta, *_ = np.linalg.lstsq(xc, yc.T, rcond=None)             # (p, nobs)
    J = beta.T                                                   # (nobs, p)
    perm = np.random.default_rng(0).permutation(n)
    h1, h2 = perm[: n // 2], perm[n // 2:]

    def _half(idx):
        xh = x[idx] - x[idx].mean(0)
        yh = pred[:, idx] - pred[:, idx].mean(1, keepdims=True)
        return np.linalg.lstsq(xh, yh.T, rcond=None)[0].T
    J1, J2 = _half(h1), _half(h2)
    res = yc - J @ xc.T
    dof = max(n - p - 1, 1)
    res_var = (res ** 2).sum(1) / dof                            # (nobs,)
    r2 = 1.0 - (res ** 2).sum(1) / np.maximum((yc ** 2).sum(1), 1e-300)
    sd0 = xc.std(0, ddof=1)
    C0 = np.cov(xc.T).reshape(p, p)
    out = dict(names=names, sd_prior=sd0, J=J, r2_median=float(np.median(r2)))
    sig2 = (np.asarray(sigma, float) * inflate) ** 2 * np.ones(pred.shape[0])
    for label, var in (('noise only', sig2), ('noise + nuisance', sig2 + res_var)):
        # J is estimated from N members: its sampling noise would add a positive bias to J^T R^-1 J (large with ~40000 data and few
        # members). Cross-fit: J1, J2 from two independent halves of the members, info = J1^T R^-1 J2 (their noises are independent).
        info = 0.5 * ((J1 / var[:, None]).T @ J2 + (J2 / var[:, None]).T @ J1)
        w, v = np.linalg.eigh(0.5 * (info + info.T))
        info = (v * np.clip(w, 0.0, None)) @ v.T + 1e-12 * np.eye(p)      # keep it positive semi-definite
        Cpost = np.linalg.inv(np.linalg.inv(C0) + info)
        sdp = np.sqrt(np.diag(Cpost))
        corr = Cpost / np.outer(sdp, sdp)
        snr = np.abs(J) * sd0[None, :] / np.sqrt(var)[:, None]   # (nobs, p): data change for a 1-sd prior change / noise
        out[label] = dict(ratio=sdp / sd0, corr=corr, snr=snr, snr_median=np.median(snr, 0), frac_snr_gt1=(snr > 1).mean(0),
                          n_eff=(snr ** 2).sum(0))
    out['res_sd_median'] = float(np.sqrt(np.median(res_var)))
    if not _null and n_null:
        # null calibration: shuffle the members of the predictions (no real Ks -> data link) and redo the analysis. A parameter is
        # only identified if its post/prior sd is clearly BELOW this null value (the estimate of J from few members is noisy).
        rng = np.random.default_rng(1)
        nulls = [analyse(ks_prior, pred[:, rng.permutation(n)], sigma, names, inflate, False, 0, True, log_prefixes) for _ in range(n_null)]
        for label in ('noise only', 'noise + nuisance'):
            out[label]['null_ratio'] = np.median([o[label]['ratio'] for o in nulls], axis=0)
    out['sigma_median'] = float(np.sqrt(np.median(sig2)))
    if verbose:
        print(f'members used: {n} | groups: {p} | data: {pred.shape[0]} | noise sd (median, pred units): {out["sigma_median"]:.4f} '
              f'| residual sd unexplained by Ks (median): {out["res_sd_median"]:.4f} | median R2 of the regression: {out["r2_median"]:.2f}')
        print('prior sd of log10 Ks:', {nm: round(float(s), 3) for nm, s in zip(names, sd0)})
        for label in ('noise only', 'noise + nuisance'):
            o = out[label]
            print(f'\n[{label}]')
            print(f'{"":6s}{"post/prior sd":>15s}{"null (shuffled)":>17s}{"median SNR":>12s}{"% data SNR>1":>14s}')
            for k, nm in enumerate(names):
                nl = o['null_ratio'][k] if 'null_ratio' in o else float('nan')
                print(f'{nm:6s}{o["ratio"][k]:15.2f}{nl:17.2f}{o["snr_median"][k]:12.2f}{100 * o["frac_snr_gt1"][k]:14.1f}')
            if p > 1:
                print('posterior correlation:\n', np.round(o['corr'], 2))
        print('\nreading: a parameter is identified only if post/prior sd is clearly BELOW its null value (shuffled members = no real link);\n         ~null = not identifiable; |corr| > 0.8 = only a combination is identified')
    return out


def plot_identifiability(out, fname, title=''):
    """Figure: (A) posterior/prior sd per group vs the null value, (B) posterior correlation, (C) distribution of the per-datum SNR."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = out['names']
    p = len(names)
    c1, c2, grey, ink, ink2 = '#257de0', '#f47230', '#8a8a8a', '#191919', '#666666'
    has_snr = 'snr' in out['noise only']
    fig, ax = plt.subplots(1, 3 if has_snr else 2, figsize=(13 if has_snr else 9.5, 3.9), constrained_layout=True)
    # A
    a = ax[0]
    xs = np.arange(p)
    w = 0.34
    for j, (label, col) in enumerate((('noise only', c1), ('noise + nuisance', c2))):
        o = out[label]
        a.bar(xs + (j - 0.5) * w, o['ratio'], w * 0.9, color=col, label=label, zorder=2)
        if 'null_ratio' in o:
            for x0, nv in zip(xs + (j - 0.5) * w, o['null_ratio']):
                a.plot([x0 - w * 0.45, x0 + w * 0.45], [nv, nv], color=ink, lw=2, zorder=3, solid_capstyle='butt')
    a.plot([], [], color=ink, lw=2, label='null (shuffled members)')
    a.axhline(1.0, color=grey, lw=0.8, ls=':')
    a.set_xticks(xs); a.set_xticklabels(names)
    a.set_ylabel('posterior sd / prior sd'); a.set_ylim(0, 1.15)
    a.set_title('A  Constrained only if the bar is\nclearly below its black tick', fontsize=10, loc='left', color=ink)
    a.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, columnspacing=1.0, handlelength=1.2)
    # B
    b = ax[1]
    C = out['noise + nuisance']['corr']
    im = b.imshow(C, vmin=-1, vmax=1, cmap='RdBu_r')
    for i in range(p):
        for k in range(p):
            b.text(k, i, f'{C[i, k]:.2f}', ha='center', va='center', fontsize=9, color='white' if abs(C[i, k]) > 0.6 else ink)
    b.set_xticks(range(p)); b.set_xticklabels(names); b.set_yticks(range(p)); b.set_yticklabels(names)
    b.set_title('B  Posterior correlation\n(|r| near 1: only a combination is identified)', fontsize=10, loc='left', color=ink)
    # C
    if has_snr:
        c = ax[2]
        snr = out['noise + nuisance']['snr']
        bins = np.logspace(-3, 1, 60)
        for k, col in zip(range(p), (c1, c2, '#00b894')):
            c.hist(np.clip(snr[:, k], bins[0], bins[-1]), bins=bins, histtype='step', color=col, lw=1.6, label=names[k])
        c.axvline(1.0, color=ink, lw=1, ls='--')
        c.set_xscale('log'); c.set_xlabel('per-datum SNR (change for a 1-sd prior shift / noise)'); c.set_ylabel('number of data')
        c.set_title('C  Most data sit left of SNR = 1', fontsize=10, loc='left', color=ink)
        c.legend(frameon=False, fontsize=8)
    for q in ax:
        for sp in ('top', 'right'):
            q.spines[sp].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=10, color=ink2)
    fig.savefig(fname, dpi=160)
    plt.close(fig)
    return fname


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('params_nc')
    ap.add_argument('--obs-err', type=float, default=10.0, help='relative ERT error [%%] assumed in that run (default 10)')
    ap.add_argument('--inflate', type=float, default=1.0, help='extra factor on the noise sd (e.g. 1.6 for chi2 = 2.6)')
    ap.add_argument('--linear-data', action='store_true', help='predictions are rhoa (not log10 rhoa): noise sd = err * |value|')
    ap.add_argument('--plot', default=None, help='png of the figure (default: <params_nc without .nc>_identifiability.png); --no-plot to skip')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()
    d = xr.open_dataset(a.params_nc)
    names = [v for v in d.data_vars if d[v].dims == ('iteration', 'member') and not v.startswith('ic')]   # Ks*, VGP, Archie ...
    ks0 = np.stack([d[k].values[0] for k in names], axis=1)       # (member, p) prior draws
    pred = d['prediction'].values[0]                              # (obs, member) prior forward run
    ok = np.isfinite(pred).all(0) & np.isfinite(ks0).all(1)
    print(f'members with a finite prior prediction: {ok.sum()} / {ok.size}')
    pred = pred[:, ok]
    ks0 = ks0[ok]
    if a.linear_data:
        sigma = a.obs_err / 100.0 * np.abs(pred.mean(1))
    else:
        sigma = LOG10E * a.obs_err / 100.0
    out = analyse(ks0, pred, sigma, names=names, inflate=a.inflate)
    if not a.no_plot:
        f = a.plot or a.params_nc.replace('.nc', '') + f'_identifiability_oe{a.obs_err:g}_inf{a.inflate:g}.png'
        print('figure:', plot_identifiability(out, f, title=f'{a.params_nc.split("/")[-1]} | obs-err {a.obs_err:g} % x {a.inflate:g}'))


if __name__ == '__main__':
    main()
