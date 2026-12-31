"""Run the planned simulation study: benchmark first, then each experiment, resumably.

Usage
-----
    python scripts/run_all.py --list                  # what is planned, and in what order
    python scripts/run_all.py --benchmark             # time 2 replications of each experiment,
                                                      # then estimate hours on this machine
    python scripts/run_all.py --run all               # run everything in priority order
    python scripts/run_all.py --run weak_overlap_lasso nonlinear_rf
    python scripts/run_all.py --summarize             # write results/experiments/<name>.csv

On a Mac, keep it awake during long runs:
    caffeinate -i python scripts/run_all.py --run all

Every finished replication is cached in results/cache/, so you can stop at any
time (Ctrl+C, closing the laptop) and rerun the same command to continue.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from autodml_did.simulation import DEFAULT_CONFIG, run_monte_carlo

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache"
OUT = ROOT / "results" / "experiments"

LASSO = {"learners": "lasso", "diagnostics": True}
RF = {"learners": "rf_fast", "diagnostics": True}
GRID = lambda k: list(np.round(np.linspace(0.6, 1.4, k), 4))  # noqa: E731

# name: (purpose, config overrides, replications). Listed in priority order.
EXPERIMENTS = {
    # --- main tables (reviewer: 1,000 replications) -------------------------------
    "main_lasso": ("Main table, Lasso learners, three doses",
                   {**LASSO, "d_grid": [0.5, 0.9, 1.3]}, 1000),
    "main_rf": ("Main table, random forests",
                {**RF, "d_grid": [0.9]}, 1000),
    # --- reviewer's priorities for JCI ---------------------------------------------
    "weak_overlap_lasso": ("Weak overlap: where avoiding a ratio should matter",
                           {**LASSO, "overlap": 3.0}, 1000),
    "weak_overlap_rf": ("Weak overlap with random forests",
                        {**RF, "overlap": 3.0}, 500),
    "nonlinear_rf": ("Nonlinear trend: a setting where forests are appropriate",
                     {**RF, "outcome": "nonlinear"}, 500),
    "nonlinear_lasso": ("Nonlinear trend with (misspecified) Lasso learners",
                        {**LASSO, "outcome": "nonlinear"}, 500),
    "dose_grid_10": ("Run time along a dose grid (10 doses)",
                     {**RF, "diagnostics": False, "d_grid": GRID(10)}, 20),
    "dose_grid_50": ("Run time along a dose grid (50 doses)",
                     {**RF, "diagnostics": False, "d_grid": GRID(50)}, 20),
    "dose_grid_100": ("Run time along a dose grid (100 doses)",
                      {**RF, "diagnostics": False, "d_grid": GRID(100)}, 20),
    # --- supporting experiments ----------------------------------------------------
    "bounded_design": ("Design that satisfies the paper's assumptions",
                       {**LASSO, "covariates": "uniform"}, 500),
    "dense_weights": ("Less sparse true weights (coefficients decay like 1/j)",
                      {**LASSO, "decay": 1.0}, 500),
    "n_1000": ("Sample size 1,000", {**LASSO, "n": 1000}, 500),
    "n_4000": ("Sample size 4,000", {**LASSO, "n": 4000}, 500),
    "n_10000": ("Sample size 10,000", {**LASSO, "n": 10000}, 500),
    "p_50": ("50 covariates", {**LASSO, "p": 50}, 500),
    "p_200": ("200 covariates", {**LASSO, "p": 200}, 500),
    "p_400": ("400 covariates", {**LASSO, "p": 400}, 500),
    "bandwidth_half": ("Half of Zhang's bandwidth", {**LASSO, "bw_mult": 0.5}, 500),
    "bandwidth_double": ("Twice Zhang's bandwidth", {**LASSO, "bw_mult": 2.0}, 500),
}


def config_of(name):
    return {**DEFAULT_CONFIG, "d_grid": [0.9], **EXPERIMENTS[name][1]}


def list_experiments():
    print(f"{'experiment':<20} {'reps':>5}  purpose")
    for name, (purpose, _, reps) in EXPERIMENTS.items():
        print(f"{name:<20} {reps:>5}  {purpose}")


def benchmark(reps=2):
    """Time a few replications of each experiment on one core and project the cost."""
    cores = os.cpu_count() or 1
    rows = []
    for name, (_, _, total) in EXPERIMENTS.items():
        start = time.perf_counter()
        run_monte_carlo(config_of(name), n_reps=reps, n_jobs=1,
                        cache_dir=ROOT / "results" / "benchmark", progress=False)
        secs = (time.perf_counter() - start) / reps
        rows.append({"experiment": name, "sec_per_rep": secs, "reps": total,
                     "core_hours": secs * total / 3600})
        print(f"{name:<20} {secs:7.1f} s/rep  ->  {secs * total / 3600:6.1f} core-hours")
    df = pd.DataFrame(rows)
    total = df["core_hours"].sum()
    print(f"\nTotal: {total:.0f} core-hours, about {total / cores:.0f} hours on this "
          f"machine's {cores} cores (replications already cached are skipped later).")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "benchmark.csv", index=False)


def run(names, n_jobs=-1):
    names = list(EXPERIMENTS) if names == ["all"] else names
    for name in names:
        purpose, _, reps = EXPERIMENTS[name]
        print(f"\n=== {name}: {purpose} ({reps} replications)")
        run_monte_carlo(config_of(name), n_reps=reps, n_jobs=n_jobs, cache_dir=CACHE)


def summarize():
    """One CSV per experiment with estimation, coverage, weight and timing summaries."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (_, _, reps) in EXPERIMENTS.items():
        try:  # summarize whatever is cached, without running anything new
            df = run_monte_carlo(config_of(name), n_reps=reps, n_jobs=1, cache_dir=CACHE,
                                 progress=False, run_missing=False)
        except FileNotFoundError:
            continue
        if df.empty:
            continue
        df = df[np.isfinite(df["att"])]
        err = df["att"] - df["truth"]
        g = df.assign(err=err, sq=err ** 2).groupby(["method", "d"])
        summary = g.agg(reps=("rep", "nunique"), bias=("err", "mean"), std=("att", "std"),
                        rmse=("sq", lambda x: np.sqrt(x.mean())), avse=("se", "mean"),
                        coverage=("covered", "mean"), n_eff=("n_eff", "mean"))
        for col in ["w_rmse", "w_max", "w_neg_share", "imbalance", "imbalance_raw"]:
            if col in df:
                summary[col] = g[col].mean()
        # extra nuisance time per replication: DML = propensity + density fits, Auto-DML = Riesz Lasso
        per_rep = df.drop_duplicates("rep")
        if "t_fit_riesz" in per_rep:
            summary["extra_sec_dml"] = (per_rep.get("t_fit_propensity", 0) + per_rep.get("t_fit_density", 0)).mean()
            summary["extra_sec_autodml"] = per_rep["t_fit_riesz"].mean()
        summary.reset_index().to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {int(summary['reps'].max())} replications summarized")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--run", nargs="+", metavar="NAME")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1, help="worker processes (-1 = all cores)")
    args = ap.parse_args()
    if args.list:
        list_experiments()
    if args.benchmark:
        benchmark()
    if args.run:
        unknown = [n for n in args.run if n != "all" and n not in EXPERIMENTS]
        if unknown:
            ap.error(f"unknown experiment(s): {unknown}. Use --list.")
        run(args.run, n_jobs=args.jobs)
    if args.summarize:
        summarize()
    if not (args.list or args.benchmark or args.run or args.summarize):
        ap.print_help()
