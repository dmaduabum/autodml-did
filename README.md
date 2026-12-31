# Auto-DML for continuous-treatment DiD

Auto-DML estimation of $ATT(d)$ in difference-in-differences with a continuous treatment, compared with the DML estimator of Zhang (2025). Supervised by Kaspar Wüthrich.

**Working paper:** [`paper/main.pdf`](paper/main.pdf) (LaTeX source in `paper/main.tex`; rebuild tables and figures with `python scripts/make_paper_outputs.py`).

**Start here:** `notebooks/walkthrough.ipynb`. It walks through the method step by step, from one simulated dataset to a full Monte Carlo study. The math is in `docs/math.md`.

## Setup

```bash
git clone https://github.com/dmaduabum/autodml-did.git
cd autodml-did
pip install -e ".[dev]"        # installs the autodml_did package and its dependencies
pytest -q                      # 10 fast checks, about 2 seconds
jupyter notebook notebooks/walkthrough.ipynb
```

## Layout

```
docs/math.md                 derivations: score, Riesz representer, tuning, variance
notebooks/walkthrough.ipynb  the walkthrough (runs in about 4 minutes with QUICK = True)
scripts/run_simulation.py    command-line Monte Carlo runner
src/autodml_did/
  dgp.py          Zhang's simulation design, the true ATT(d), the true Riesz representer
  kernels.py      kernels, K_h, bandwidth rule
  dictionary.py   basis functions b(X) for the Riesz representer
  riesz.py        minimum-distance Lasso with the Chernozhukov–Newey–Singh penalty
  nuisance.py     random forest / Lasso / neural-net specifications
  estimators.py   cross-fitted Zhang and Auto-DML estimators (shared folds and fits)
  simulation.py   parallel, cached, timed Monte Carlo; summary table
  utils.py        stage timer, config hashing
tests/            unit tests
results/cache/    cached replications (one folder per configuration)
```

## Running simulations

```bash
# Zhang's Table 1 setting: n = 2000, random forests, 500 replications, all cores
python scripts/run_simulation.py --n 2000 --reps 500 --learners rf

# a whole ATT curve with Lasso learners
python scripts/run_simulation.py --n 2000 --reps 200 --learners lasso --d 0.5 0.7 0.9 1.1 1.3
```

* **Resumable:** each finished replication is saved to `results/cache/<config-hash>/`. Stop with Ctrl+C and re-run the same command to continue.
* **Parallel:** `--jobs -1` uses every core; each worker is limited to one thread.
* **Timed:** the output reports seconds per replication, and the saved draws include the time per stage.

## Results

The working paper reports the full Monte Carlo study (design of Zhang 2025, $p = 100$ covariates, true $ATT(d) = -0.5d^2$). Headline numbers at $d = 0.9$, $n = 2{,}000$:

| Learners | Method | Reps | Bias | Std | AVSE | Coverage |
|---|---|---|---|---|---|---|
| Lasso | DML (Zhang) | 200 | −0.013 | 0.160 | 0.164 | 0.91 |
| Lasso | Auto-DML | 200 | −0.020 | 0.160 | 0.164 | 0.91 |
| Random forest | DML (Zhang) | 100 | −0.112 | 0.175 | 0.169 | 0.86 |
| Random forest | Auto-DML | 100 | −0.123 | 0.166 | 0.166 | 0.85 |

Summary CSVs for every configuration are in `results/paper/`. The cached replications are not in the repository; rerun the commands above (results are cached locally as they finish).

## Citation

```bibtex
@techreport{maduabum2026autodml,
  title  = {Automatic Debiased Machine Learning for Difference-in-Differences with a Continuous Treatment},
  author = {Maduabum, Dili},
  year   = {2026},
  note   = {Working paper}
}
```

## License

MIT (code). The paper in `paper/` is a working paper; please cite rather than redistribute.
