"""Auto-DML for difference-in-differences with a continuous treatment.

Modules
-------
dgp          Simulated panels from Zhang (2025) with a known ATT(d).
kernels      Kernels, K_h, and the bandwidth rule.
dictionary   Basis functions b(X) for the Riesz representer.
riesz        Minimum-distance Lasso for the Riesz representer (Auto-DML).
nuisance     Machine-learning specifications for the nuisance functions.
estimators   Cross-fitted Zhang (DML) and Auto-DML estimators of ATT(d).
simulation   Monte Carlo runner: parallel, cached, timed.
utils        Timers and small helpers.
"""

from .dgp import simulate_panel, true_att
from .estimators import estimate_att
from .simulation import run_monte_carlo, summarize

__all__ = ["simulate_panel", "true_att", "estimate_att", "run_monte_carlo", "summarize"]
__version__ = "0.1.0"
