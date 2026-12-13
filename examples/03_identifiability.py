"""Which parameter combinations does the data constrain? Run: python examples/03_identifiability.py"""
import numpy as np

from da_diagnostics.identifiability import analyse

rng = np.random.default_rng(0)
n_ens, n_par, n_obs = 64, 3, 100
prior = rng.normal(size=(n_ens, n_par)) * 0.5
G = rng.normal(size=(n_obs, n_par)); G[:, 2] = 0.01 * rng.normal(size=n_obs)   # parameter 2 barely seen
pred = G @ prior.T                       # (n_obs, n_ens)
out = analyse(prior, pred, sigma=0.05, names=['Ks0', 'Ks1', 'Ks2'], log_prefixes=())
