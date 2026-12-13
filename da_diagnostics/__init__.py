"""Simulator-independent diagnostics for ensemble data assimilation.

    contract         the dataset layout every check reads, and `from_arrays` to build it from any DA code
    checks           PASS / WARN / FAIL health check of ONE run
    compare          paired-seed verdicts BETTER / WORSE / INCONCLUSIVE between variants
    identifiability  which parameters the data can constrain (from the PRIOR ensemble, no new simulation)
    toy              a linear-Gaussian twin with ES-MDA and injectable failures (examples, tests)
"""
from .checks import THRESH, check_dataset, file_hashes, summarise
from .compare import agg_table, compare, coverage_nominal, decide, lower_better, per_key
from .contract import from_arrays

__all__ = ["THRESH", "check_dataset", "file_hashes", "summarise", "agg_table", "compare", "coverage_nominal", "decide",
           "lower_better", "per_key", "from_arrays"]
