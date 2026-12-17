"""Simulator-independent diagnostics and hypothesis tests for ensemble data assimilation.

    contract         the dataset layouts the library reads (`from_arrays`: ES-MDA / iterative, `from_cycles`: sequential filters)
    checks           PASS / WARN / FAIL health check of ONE run
    scores           CRPS, coverage, spread/skill, run summaries against an open loop
    compare          paired-seed verdicts BETTER / WORSE / INCONCLUSIVE between variants; acceptance of a cheaper setting
    pf               effective sample size and genealogy (inbreeding) of resampling filters
    prior            prior centring in prior sigmas, finite-ensemble noise floor
    identifiability  which parameters the data can constrain (from the PRIOR ensemble, no new simulation)
    hypotheses       plan -> run -> collect -> verdict -> report for a set of variants; a study plugs in through `Study`
    toy              linear-Gaussian twins (ES-MDA, EnKF, PF) with injectable failures (examples, tests)
"""
from .checks import THRESH, check_dataset, file_hashes, summarise
from .compare import accept_within_spread, agg_table, compare, coverage_nominal, decide, lower_better, per_key
from .contract import from_arrays, from_cycles
from .scores import crps_ensemble, ensemble_scores, spread_skill_target, summarize_run

__all__ = ["THRESH", "check_dataset", "file_hashes", "summarise", "accept_within_spread", "agg_table", "compare",
           "coverage_nominal", "decide", "lower_better", "per_key", "from_arrays", "from_cycles", "crps_ensemble",
           "ensemble_scores", "spread_skill_target", "summarize_run"]
