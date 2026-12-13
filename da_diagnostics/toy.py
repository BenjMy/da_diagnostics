"""Tiny linear-Gaussian twin experiment with ES-MDA, to exercise the checks with NO simulator.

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
