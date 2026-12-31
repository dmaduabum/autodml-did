"""Build the tables and figures in paper/ from cached Monte Carlo replications.

Usage:  python scripts/make_paper_outputs.py
"""
import glob
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from autodml_did.dgp import simulate_panel, covariate_matrix, true_att
from autodml_did.dictionary import Dictionary
from autodml_did.kernels import bandwidth, kernel_weights
from autodml_did.riesz import fit_rho_cv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
os.makedirs(os.path.join(PAPER, "figures"), exist_ok=True)
NAMES = {"zhang": "DML (Zhang)", "autodml": "Auto-DML"}


def load_runs():
    """Return {config-dict-as-json: DataFrame of all replications}."""
    runs = []
    for folder in glob.glob(os.path.join(ROOT, "results/cache/*")):
        cfg = json.load(open(os.path.join(folder, "config.json")))
        files = sorted(glob.glob(os.path.join(folder, "rep_*.pkl")))
        if files:
            df = pd.concat([pickle.load(open(f, "rb")) for f in files], ignore_index=True)
            runs.append((cfg, df))
    return runs


def stats(g):
    undefined = int((~np.isfinite(g["att"])).sum())        # a training fold had no units within h of d
    g = g[np.isfinite(g["att"])]
    err = g["att"] - g["truth"]
    return pd.Series({"reps": g["rep"].nunique(), "undefined": undefined, "bias": err.mean(), "std": g["att"].std(),
                      "rmse": np.sqrt((err ** 2).mean()), "avse": g["se"].mean(),
                      "cover": g["covered"].mean(), "n_eff": g["n_eff"].mean()})


def latex_table(rows, with_n):
    cols = "l" + ("r" if with_n else "") + "lrrrrrr"
    head = (r"\begin{tabular}{" + cols + "}\n\\toprule\n"
            + ("$d$ & $n$ & " if with_n else "$d$ & ")
            + r"Method & Bias & Std & RMSE & AVSE & Cover & $n_{\text{eff}}$ \\" + "\n\\midrule\n")
    body, last = "", None
    for r in rows:
        key = (r["d"], r.get("n"))
        if last is not None and key != last and r["d"] != last[0]:
            body += "\\addlinespace\n"
        first = f"{r['d']:.1f} & " + (f"{int(r['n']):,} & " if with_n else "")
        body += (first + f"{NAMES[r['method']]} & {r['bias']:.3f} & {r['std']:.3f} & {r['rmse']:.3f} & "
                 f"{r['avse']:.3f} & {r['cover']:.2f} & {r['n_eff']:.0f} \\\\\n")
        last = key
    return head + body + "\\bottomrule\n\\end{tabular}\n"


def tables(runs):
    lasso, rf = [], []
    for cfg, df in runs:
        s = df.groupby(["method", "d"]).apply(stats, include_groups=False).reset_index()
        s["n"] = cfg["n"]
        if cfg["learners"] == "lasso" and len(cfg["d_grid"]) > 1:
            lasso.append(s)
        elif cfg["learners"].startswith("rf"):
            rf.append(s)
    lasso = pd.concat(lasso).sort_values(["d", "n", "method"], ascending=[True, True, False])
    rf = pd.concat(rf).sort_values("method", ascending=False)
    reps = sorted(set(lasso["reps"].astype(int)))
    with open(os.path.join(PAPER, "tables/tab_lasso.tex"), "w") as f:
        f.write(latex_table(lasso.to_dict("records"), with_n=True))
    with open(os.path.join(PAPER, "tables/tab_rf.tex"), "w") as f:
        f.write(latex_table(rf.to_dict("records"), with_n=False))
    print(lasso.round(3).to_string(), "\n", rf.round(3).to_string())
    print("lasso reps:", reps, " rf reps:", sorted(set(rf["reps"].astype(int))))
    return lasso


def fig_tstat(runs):
    for cfg, df in runs:
        if cfg["learners"] == "lasso" and cfg["n"] == 2000 and len(cfg["d_grid"]) > 1:
            g = df[(df["method"] == "autodml") & np.isclose(df["d"], 0.9)]
            t = (g["att"] - g["truth"]) / g["se"]
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.hist(t, bins=20, density=True, color="#9bb7d4", edgecolor="white", label="Auto-DML $t$-statistic")
            x = np.linspace(-4, 4, 200)
            ax.plot(x, norm.pdf(x), color="#1f3b5a", lw=2, label="$N(0,1)$")
            ax.set_xlim(-4, 4)
            ax.set_xlabel(r"$(\hat\theta(d)-\theta(d))\,/\,\widehat{SE}$")
            ax.set_ylabel("Density")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(PAPER, "figures/fig_tstat.pdf"))
            print(f"t-stat: mean {t.mean():.3f}, sd {t.std():.3f}, reps {len(t)}")


def true_localized_riesz(X, d, h, n_grid=401):
    """a_{0,h}(X) = E[K_h(D-d) | X] / P(D=0|X), integrating the known dose density."""
    from scipy.special import expit
    from scipy.stats import beta as beta_dist
    p = X.shape[1]
    j = np.arange(1, p + 1)
    g = expit(X @ (0.5 / j ** 2))
    m = expit(-(X @ (0.3 / j ** 2)))
    u = np.linspace(-1, 1, n_grid)
    K = 0.75 * (1 - u ** 2)
    dens = beta_dist.pdf((d + u[None, :] * h) - m[:, None], 2, 2)          # f(d+uh | X, D>0)
    fh = (1 - g) * np.trapezoid(K[None, :] * dens, u, axis=1)
    return fh / g


def fig_riesz(seed=7, n=2000, d=0.9):
    data = simulate_panel(n, seed=seed)
    X, D, C = covariate_matrix(data), data["D"].to_numpy(), data["ctrl"].to_numpy()
    h = bandwidth(D)
    K = kernel_weights(D, d, h)
    dic = Dictionary("linear_squares")
    B = dic.fit_transform(X)
    rho, c1 = fit_rho_cv(B, K, C)
    a_hat, a_true = B @ rho, true_localized_riesz(X, d, h)
    mask = C == 1
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.scatter(a_true[mask], a_hat[mask], s=6, alpha=0.35, color="#1f3b5a", edgecolor="none")
    lim = [0, np.quantile(np.r_[a_true[mask], a_hat[mask]], 0.995)]
    ax.plot(lim, lim, "--", color="#b5523b", lw=1.2)
    ax.set_xlim(lim); ax.set_ylim(min(0, a_hat[mask].min()), lim[1])
    ax.set_xlabel(r"true weight $a_{0,h}(X_i)$")
    ax.set_ylabel(r"learned weight $\hat a(X_i)$")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "figures/fig_riesz.pdf"))
    corr = np.corrcoef(a_true[mask], a_hat[mask])[0, 1]
    # balance check on the first covariates: weighted controls vs kernel-weighted near-d units
    Xs = (X - X.mean(0)) / X.std(0)
    target = (K[:, None] * Xs).mean(0)
    weighted = (C[:, None] * a_hat[:, None] * Xs).mean(0)
    raw = Xs[mask].mean(0) * mask.mean() * K.mean() / mask.mean()
    print(f"riesz: c1={c1}, h={h:.4f}, corr={corr:.3f}, mean a_hat={a_hat[mask].mean():.3f}, "
          f"mean a_true={a_true[mask].mean():.3f}")
    print("balance X1..X4 target", target[:4].round(3), "weighted", weighted[:4].round(3),
          "unweighted", (K.mean() * Xs[mask].mean(0))[:4].round(3))


if __name__ == "__main__":
    runs = load_runs()
    tables(runs)
    fig_tstat(runs)
    fig_riesz()
