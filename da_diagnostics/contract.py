"""The dataset layout read by the checks (what pyCATHY's ES-MDA writes to `<run>_params.nc`, and what any other DA code can write).

    <parameter name>   (iteration, member)       physical units; iteration 0 = prior draws, last = posterior
    prediction         (run, obs, member)        model equivalent of the data; run 0 = prior ensemble, last = posterior run
    misfit             (run,)                    reduced chi-square of each run (1 = fit at the noise level)
    valid              (member,)                 bool, members still alive at the end
    alpha              (update,)                 optional: ES-MDA inflation factors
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
