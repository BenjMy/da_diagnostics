"""Tiny linear-Gaussian twin experiments (ES-MDA: run_esmda; EnKF / PF / open loop: run_sequential), to exercise the
checks, scores and hypothesis framework with NO simulator.

    y = G @ theta + unestimable_error + noise        (G: n_obs x n_par, theta: log-parameters)
Failure injections reproduce the failures met with real runs:
    frozen=True      predictions do not depend on the parameters   (updates never reach the model)
    field_sigma>0    per-member random error the parameters cannot represent (misfit floor, biased parameters)
    n_dead           members dropped (valid=False)
"""
import numpy as np

from .contract import from_arrays


def run_esmda(n_par=3, n_obs=200, n_ens=32, n_iter=4, sigma=0.05, field_sigma=0.0, frozen=False, n_dead=0,
              seed=0, prior_sd=0.5):
    """Returns (Dataset in contract layout, truth dict in physical units)."""
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(n_obs, n_par)) / np.sqrt(n_par)
    names = [f'Ks{i}' for i in range(n_par)]
    th_true = rng.normal(size=n_par) * 0.3
    truth = {n: float(np.exp(t)) for n, t in zip(names, th_true)}
    y_true = G @ th_true
    y = y_true + rng.normal(size=n_obs) * sigma

    frozen_P0 = rng.normal(size=(n_obs, n_ens)) * 0.1

    def model(th):                                           # th (n_par, n_ens) -> (n_obs, n_ens)
        out = frozen_P0[:, :th.shape[1]].copy() if frozen else G @ th   # frozen: members differ, but not through theta
        if field_sigma > 0:                                  # a different realisation per member and per call
            out = out + rng.normal(size=out.shape) * field_sigma
        return out

    th = rng.normal(size=(n_par, n_ens)) * prior_sd
    alive = np.ones(n_ens, bool)
    if n_dead:
        alive[rng.choice(n_ens, n_dead, replace=False)] = False
    alpha = np.full(n_iter, float(n_iter))
    hist, preds, mis = [th.copy()], [], []

    def chi2(P):
        return float(np.mean((P[:, alive].mean(1) - y) ** 2) / sigma ** 2)

    P = model(th)
    preds.append(P.copy()); mis.append(chi2(P))
    for a in alpha:
        A, Y = th[:, alive], P[:, alive]
        dA, dY = A - A.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
        n = A.shape[1] - 1
        Cay, Cyy = dA @ dY.T / n, dY @ dY.T / n
        # scalar-noise ES-MDA, solved in the ensemble space (n_obs can be large)
        K = Cay @ np.linalg.inv(Cyy + a * sigma ** 2 * np.eye(n_obs))
        d = y[:, None] + np.sqrt(a) * sigma * rng.normal(size=(n_obs, A.shape[1]))
        th[:, alive] = A + K @ (d - Y)
        P = model(th)
        preds.append(P.copy()); mis.append(chi2(P)); hist.append(th.copy())
    params = {n: np.exp(np.array([h[i] for h in hist])) for i, n in enumerate(names)}
    ds = from_arrays(params, prediction=np.array(preds).transpose(0, 1, 2), misfit=mis, valid=alive, alpha=alpha)
    return ds, truth


def run_sequential(da='enkf', n_state=40, n_obs=10, n_cycles=15, n_ens=32, sigma=0.3, model_sd=0.2, prior_sd=1.0,
                   inflation=1.0, jitter=0.0, resample_frac=1.0, seed=0):
    """Linear-Gaussian twin with a SEQUENTIAL filter: AR(1) state x_{k+1} = 0.95 x_k + model noise, a smooth spatial field;
    every cycle observes n_obs evenly spaced nodes with noise sigma.

        da = 'enkf'   stochastic EnKF (perturbed observations); `inflation` multiplies the analysis anomalies
        da = 'pf'     bootstrap particle filter: resampled (systematic) when N_eff < resample_frac * N (1.0 = every cycle,
                      as a PF without tempering); `jitter` adds state noise after resampling (0 = exact copies: inbreeding).
                      Weights are NOT carried to the next cycle when it does not resample (kept simple on purpose)
        da = 'none'   open loop
    Returns (sequential Dataset of contract.from_cycles, truth (n_cycle, n_state), scores DataFrame of scores.ensemble_scores)."""
    from .contract import from_cycles
    from .scores import ensemble_scores
    rng_t = np.random.default_rng([seed, 0])         # truth and data: the same for every filter of a seed (paired runs)
    rng = np.random.default_rng([seed, 1])           # ensemble and filter
    xs = np.arange(n_state)
    C = np.exp(-0.5 * ((xs[:, None] - xs[None, :]) / 4.0) ** 2) + 1e-6 * np.eye(n_state)
    L = np.linalg.cholesky(C)
    H = np.linspace(0, n_state - 1, n_obs).round().astype(int)

    def step(x, r):
        return 0.95 * x + model_sd * (L @ r.standard_normal(x.shape))

    truth = L @ rng_t.standard_normal(n_state) * prior_sd
    ens = L @ rng.standard_normal((n_state, n_ens)) * prior_sd
    F, A, W, P, T = [], [], [], [], []
    for _ in range(n_cycles):
        truth = step(truth[:, None], rng_t)[:, 0]
        ens = step(ens, rng)
        y = truth[H] + sigma * rng_t.standard_normal(n_obs)
        fc = ens.copy()
        par = np.arange(n_ens)
        w = np.full(n_ens, 1.0 / n_ens)
        if da == 'enkf':
            Xa = ens - ens.mean(1, keepdims=True)
            Y = ens[H]
            Ya = Y - Y.mean(1, keepdims=True)
            K = (Xa @ Ya.T) @ np.linalg.inv(Ya @ Ya.T + (n_ens - 1) * sigma ** 2 * np.eye(n_obs))
            an = ens + K @ (y[:, None] + sigma * rng.standard_normal((n_obs, n_ens)) - Y)
            if inflation != 1.0:
                m = an.mean(1, keepdims=True)
                an = m + inflation * (an - m)
        elif da == 'pf':
            ll = -0.5 * np.sum((y[:, None] - ens[H]) ** 2, axis=0) / sigma ** 2
            w = np.exp(ll - ll.max())
            w /= w.sum()
            if 1.0 / np.sum(w ** 2) < resample_frac * n_ens + 1e-9:
                u = (rng.random() + np.arange(n_ens)) / n_ens
                par = np.minimum(np.searchsorted(np.cumsum(w), u), n_ens - 1)
            an = ens[:, par]
            if jitter > 0:
                an = an + jitter * (L @ rng.standard_normal(an.shape))
        else:
            an = ens.copy()
        F.append(fc); A.append(an); W.append(w); P.append(par); T.append(truth.copy())
        ens = an
    ds = from_cycles(np.array(F), np.array(A), is_analysis=np.full(n_cycles, da != 'none'),
                     weights=np.array(W), parent=np.array(P))
    truth = np.array(T)
    scores = ensemble_scores(np.transpose(np.array(A), (0, 2, 1)), truth)
    return ds, truth, scores
