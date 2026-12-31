"""Run (or resume) the Monte Carlo study from the command line.

Examples
--------
Zhang's design, both estimators, random forests, 500 replications, all cores:
    python scripts/run_simulation.py --n 2000 --reps 500 --learners rf

Quick look with Lasso learners and a whole ATT curve:
    python scripts/run_simulation.py --n 2000 --reps 100 --learners lasso --d 0.5 0.9 1.3

Interrupt any time (Ctrl+C): finished replications are cached, and re-running the
same command picks up where it stopped.
"""

import argparse
from pathlib import Path

from autodml_did.simulation import run_monte_carlo, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000, help="sample size")
    ap.add_argument("--p", type=int, default=100, help="number of covariates")
    ap.add_argument("--reps", type=int, default=500, help="Monte Carlo replications")
    ap.add_argument("--d", type=float, nargs="+", default=[0.9], help="dose(s) for ATT(d)")
    ap.add_argument("--learners", default="rf", choices=["rf", "rf_fast", "lasso", "nn"])
    ap.add_argument("--methods", nargs="+", default=["zhang", "autodml"], choices=["zhang", "autodml"])
    ap.add_argument("--dose", default="zhang", choices=["zhang", "notebook"], help="DGP dose design")
    ap.add_argument("--kernel", default="epanechnikov", choices=["epanechnikov", "gaussian"])
    ap.add_argument("--dictionary", default="linear_squares", choices=["linear_squares", "poly"])
    ap.add_argument("--no-riesz-cv", action="store_true", help="fix c1 = 1 instead of cross-validating it")
    ap.add_argument("--jobs", type=int, default=-1, help="worker processes (-1 = all cores)")
    ap.add_argument("--cache", default="results/cache", help="cache folder")
    ap.add_argument("--out", default="results", help="folder for the summary CSV")
    args = ap.parse_args()

    config = {
        "n": args.n, "p": args.p, "d_grid": args.d, "learners": args.learners,
        "methods": args.methods, "dose": args.dose, "kernel": args.kernel,
        "dictionary": {"kind": args.dictionary, "degree": 3, "n_components": 10},
        "riesz_cv": not args.no_riesz_cv,
    }
    results = run_monte_carlo(config, n_reps=args.reps, n_jobs=args.jobs, cache_dir=args.cache)
    table = summarize(results)
    print(table.to_string(index=False, float_format="{:.4f}".format))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"summary_n{args.n}_p{args.p}_{args.learners}_{args.dose}.csv"
    table.to_csv(out / name, index=False)
    results.to_pickle(out / name.replace("summary", "draws").replace(".csv", ".pkl"))
    print(f"\nsaved {out / name}")


if __name__ == "__main__":
    main()
