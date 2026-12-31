"""Monte Carlo runner: parallel over replications, cached to disk, timed.

* Parallel: replications run in separate processes (joblib/loky). Each process is
  limited to one BLAS/OpenMP thread so workers don't fight over cores.
* Cached: every finished replication is pickled to
  results/cache/<config-hash>/rep_00042.pkl. Re-running the same config skips
  finished replications, so an interrupted run resumes where it stopped.
  Changing any setting changes the hash and starts a fresh folder.
* Timed: each replication records its total time and the time per stage
  (outcome, propensity, density, dictionary, Riesz).
* Progress: a tqdm bar over replications.
"""

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from .dgp import simulate_panel, true_att
from .dictionary import Dictionary
from .estimators import estimate_att
from .utils import StageTimer, config_hash

DEFAULT_CONFIG = {
    "n": 2000,                     # sample size
    "p": 100,                      # number of covariates
    "dose": "zhang",               # DGP dose design ("zhang" or "notebook")
    "d_grid": [0.9],               # doses at which ATT(d) is estimated
    "learners": "rf",              # nuisance learners (see nuisance.learner_specs)
    "methods": ["zhang", "autodml"],
    "n_folds": 5,
    "kernel": "epanechnikov",
    "dictionary": {"kind": "linear_squares", "degree": 3, "n_components": 10},
    "riesz_cv": True,
    "seed": 923,                   # replication r uses seed + r
}


def run_replication(rep, config):
    """Simulate one dataset, estimate ATT(d), and return one row per (method, d)."""
    start = time.perf_counter()
    timer = StageTimer()
    data = simulate_panel(config["n"], config["p"], seed=config["seed"] + rep, dose=config["dose"])
    with threadpool_limits(1):
        out = estimate_att(
            data, config["d_grid"], learners=config["learners"], methods=tuple(config["methods"]),
            n_folds=config["n_folds"], kernel=config["kernel"],
            dictionary=Dictionary(**config["dictionary"]), riesz_cv=config["riesz_cv"],
            seed=config["seed"] + rep, timer=timer)
    out["rep"] = rep
    out["truth"] = true_att(out["d"])
    out["covered"] = ((out["ci_low"] <= out["truth"]) & (out["truth"] <= out["ci_high"])).astype(int)
    out["seconds"] = time.perf_counter() - start
    for stage, secs in timer.as_dict().items():
        out[f"t_{stage}"] = secs
    return out


def run_monte_carlo(config=None, n_reps=500, n_jobs=-1, cache_dir="results/cache", resume=True,
                    progress=True):
    """Run (or resume) a Monte Carlo study.

    Parameters
    ----------
    config : dict, optional
        Overrides for DEFAULT_CONFIG, e.g. {"n": 10000, "learners": "rf_fast"}.
    n_reps : int
        Number of replications.
    n_jobs : int
        Worker processes (-1 = all cores).
    cache_dir : str or Path
        Root folder for cached replications.
    resume : bool
        Reuse replications already in the cache.

    Returns
    -------
    DataFrame with one row per (replication, method, d).
    """
    config = {**DEFAULT_CONFIG, **(config or {})}
    folder = Path(cache_dir) / config_hash(config)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))

    def path(rep):
        return folder / f"rep_{rep:05d}.pkl"

    todo = [r for r in range(n_reps) if not (resume and path(r).exists())]
    if progress:
        print(f"cache: {folder}  |  {n_reps - len(todo)} cached, {len(todo)} to run")

    def run_and_save(rep):
        out = run_replication(rep, config)
        with open(path(rep), "wb") as f:
            pickle.dump(out, f)
        return rep

    if todo:
        jobs = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(run_and_save)(r) for r in todo)
        for _ in tqdm(jobs, total=len(todo), disable=not progress, desc="replications"):
            pass

    frames = []
    for r in range(n_reps):
        with open(path(r), "rb") as f:
            frames.append(pickle.load(f))
    return pd.concat(frames, ignore_index=True)


def summarize(results):
    """Bias, Std, RMSE, AVSE, coverage and time per (method, d), as in Zhang's Table 1.

    AVSE is the average estimated standard error; it should be close to Std if the
    variance estimator is right.
    """
    def stats(g):
        err = g["att"] - g["truth"]
        return pd.Series({
            "reps": len(g),
            "bias": err.mean(),
            "std": g["att"].std(ddof=0),
            "rmse": np.sqrt((err**2).mean()),
            "avse": g["se"].mean(),
            "coverage": g["covered"].mean(),
            "sec_per_rep": g["seconds"].mean(),
        })
    return results.groupby(["method", "d"]).apply(stats, include_groups=False).reset_index()
