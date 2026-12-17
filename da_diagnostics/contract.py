"""The dataset layouts the library reads. Any DA code can write them; `from_arrays` / `from_cycles` build them from plain arrays.

1. Iterative / smoother runs (ES-MDA; what pyCATHY's ES-MDA writes to `<run>_params.nc`), read by `checks.check_dataset`:

    <parameter name>   (iteration, member)       physical units; iteration 0 = prior draws, last = posterior
    prediction         (run, obs, member)        model equivalent of the data; run 0 = prior ensemble, last = posterior run
    misfit             (run,)                    reduced chi-square of each run (1 = fit at the noise level)
    valid              (member,)                 bool, members still alive at the end
    alpha              (update,)                 optional: ES-MDA inflation factors

2. Sequential filters (EnKF, PF, ...), read by `pf.genealogy_ds` and `checks.check_cycles`:

    forecast           (cycle, state, member)    state before the analysis of each cycle
    analysis           (cycle, state, member)    state after the analysis (= forecast where the cycle has no analysis)
    time               (cycle,)                  optional: time of each cycle (any unit)
    is_analysis        (cycle,)                  bool, the cycle assimilated data
    valid              (cycle, member)           bool, member alive (False = rejected / crashed / NaN)
    weights            (cycle, member)           optional (PF): normalised analysis weights
    parent             (cycle, member)           optional (PF): index of the forecast member each analysed member is a copy of;
                                                 when absent it is reconstructed from the states (exact only without jitter)
    param_<name>       (cycle, member)           optional: parameter values after the analysis of each cycle
"""
import numpy as np
import xarray as xr


def from_arrays(params, prediction=None, misfit=None, valid=None, alpha=None):
    """params: {name: array (n_iter + 1, n_member)}; prediction: (n_run, n_obs, n_member). Returns the xarray.Dataset above."""
    if not params:
        raise ValueError("params is empty")
    shapes = {np.shape(a) for a in params.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"every parameter must be (iteration, member) with the same shape, got {sorted(shapes)}")
    n_it, n_ens = next(iter(shapes))
    data = {k: (("iteration", "member"), np.asarray(a, float)) for k, a in params.items()}
    if prediction is not None:
        p = np.asarray(prediction, float)
        if p.ndim != 3 or p.shape[2] != n_ens:
            raise ValueError(f"prediction must be (run, obs, member={n_ens}), got {p.shape}")
        data["prediction"] = (("run", "obs", "member"), p)
    if misfit is not None:
        data["misfit"] = (("run",), np.asarray(misfit, float))
    data["valid"] = (("member",), np.ones(n_ens, bool) if valid is None else np.asarray(valid, bool))
    if alpha is not None:
        data["alpha"] = (("update",), np.asarray(alpha, float))
    return xr.Dataset(data)


def from_cycles(forecast, analysis=None, time=None, is_analysis=None, valid=None, weights=None, parent=None, params=None):
    """Sequential-filter layout (see 2. above). forecast / analysis: (n_cycle, n_state, n_member); params: {name: (n_cycle, n_member)}."""
    f = np.asarray(forecast, float)
    if f.ndim != 3:
        raise ValueError(f"forecast must be (cycle, state, member), got {f.shape}")
    nc, _, ne = f.shape
    a = f.copy() if analysis is None else np.asarray(analysis, float)
    if a.shape != f.shape:
        raise ValueError(f"analysis {a.shape} must have the shape of forecast {f.shape}")
    data = {'forecast': (('cycle', 'state', 'member'), f), 'analysis': (('cycle', 'state', 'member'), a)}
    if is_analysis is None:
        is_analysis = np.ones(nc, bool) if analysis is not None else np.zeros(nc, bool)
    data['is_analysis'] = (('cycle',), np.asarray(is_analysis, bool).reshape(nc))
    if valid is None:
        valid = np.isfinite(f).all(axis=1) & np.isfinite(a).all(axis=1)
    data['valid'] = (('cycle', 'member'), np.asarray(valid, bool).reshape(nc, ne))
    for name, arr, dt in (('weights', weights, float), ('parent', parent, int)):
        if arr is not None:
            arr = np.asarray(arr, dt)
            if arr.shape != (nc, ne):
                raise ValueError(f"{name} must be (cycle={nc}, member={ne}), got {arr.shape}")
            data[name] = (('cycle', 'member'), arr)
    for k, v in (params or {}).items():
        v = np.asarray(v, float)
        if v.shape != (nc, ne):
            raise ValueError(f"param {k} must be (cycle={nc}, member={ne}), got {v.shape}")
        data[f'param_{k}'] = (('cycle', 'member'), v)
    coords = {'cycle': np.arange(nc) if time is None else np.asarray(time, float)}
    return xr.Dataset(data, coords=coords)
