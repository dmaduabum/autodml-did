"""Cross-fitted estimators of ATT(d): Zhang (2025) DML and Auto-DML.

Both estimators share one orthogonal score (see docs/math.md):

    ATT_h(d) = E[ (K_h(D - d) - 1{D=0} a_0(X)) (dY - mu_0(X)) ] / f_D(d)

    mu_0(X) = E[dY | X, D = 0]            outcome trend of controls
    a_0(X)  = f_h(d | X) / P(D = 0 | X)    reweighting of controls (Riesz representer)
    f_D(d)  = E[K_h(D - d)]                density of the dose at d

They differ only in how a_0 is estimated:

    Zhang     a_hat = f_h_hat(d | X) / g_hat(X)   two ML fits, then a ratio
    Auto-DML  a_hat = b(X)'rho_hat                 one Lasso on observable moments

Efficiency choices
------------------
* mu_0 (and g for Zhang) do not depend on d, so they are fit once per fold and
  reused for every d in d_grid.
* When both methods run, they share the same folds and the same mu_0 fit, so
  their difference reflects only how a_0 is estimated.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.model_selection import KFold

from .dgp import covariate_matrix
from .dictionary import Dictionary
from .kernels import bandwidth, kernel_weights
from .nuisance import learner_specs
from .riesz import fit_rho, fit_rho_cv
from .utils import StageTimer


def estimate_att(data, d_grid, h=None, learners="rf", methods=("zhang", "autodml"),
                 n_folds=5, kernel="epanechnikov", dictionary=None, riesz_cv=True,
                 clip=0.01, level=0.95, seed=0, timer=None, truncate=None, truth=None):
    """Estimate ATT(d) at one or more doses by cross-fitting.

    Parameters
    ----------
    data : DataFrame with columns dY, D, ctrl, X_1..X_p (see dgp.simulate_panel).
    d_grid : float or sequence of floats
        Dose(s) at which to estimate ATT(d).
    h : float, optional
        Kernel bandwidth. Defaults to Zhang's rule 1.06 * sd(D | D > 0) * n^(-1/4).
    learners : str or dict
        A name passed to nuisance.learner_specs, or a dict of sklearn estimators
        with keys "outcome", "propensity", "density".
    methods : tuple of {"zhang", "autodml"}
    dictionary : Dictionary, optional
        Basis for the Riesz representer (Auto-DML). Defaults to [1, X, X^2].
    riesz_cv : bool
        Choose the Riesz penalty constant c1 by cross-validation (slower, more robust).
    clip : float
        Propensity estimates are clipped to [clip, 1 - clip] (Zhang only).
    timer : StageTimer, optional
        Accumulates time spent in each stage.
    truncate : (float, float), optional
        Clip the Auto-DML weights to [lo, hi]. The theory (Theorem 1) uses weights
        truncated to [0, A] with A an upper bound on the true weight; truncation
        can only reduce the weight error, but the truncated weights no longer
        satisfy the balance condition exactly. Default: no truncation.
    truth : callable, optional
        truth(X, d, h) -> true weights a_0(X). When given, weight diagnostics are
        recorded for every method: RMSE over test-fold controls, largest absolute
        weight, share of negative weights, and covariate imbalance after weighting.

    Returns
    -------
    DataFrame with one row per (method, d): att, se, ci_low, ci_high, n_eff,
    plus diagnostics (c1 chosen for Auto-DML, mean a_hat over controls).
    """
    timer = timer or StageTimer()
    d_grid = np.atleast_1d(np.asarray(d_grid, dtype=float))
    X = covariate_matrix(data)
    dY, D, ctrl = data["dY"].to_numpy(), data["D"].to_numpy(), data["ctrl"].to_numpy()
    n = len(data)
    h = bandwidth(D) if h is None else h
    specs = learner_specs(learners, seed) if isinstance(learners, str) else learners
    dictionary = dictionary or Dictionary("linear_squares")

    # per (method, d): lists over folds of numerator scores, kernel weights, f_D, diagnostics
    pieces = {(m, d): {"num": [], "K": [], "fD": [], "c1": [], "a_ctrl": [], "diag": []}
              for m in methods for d in d_grid}
    Xs = (X - X.mean(0)) / X.std(0)                 # standardized covariates for balance checks

    for train, test in KFold(n_folds, shuffle=True, random_state=seed).split(X):
        Xtr, Xte = X[train], X[test]
        ctrl_tr, ctrl_te = ctrl[train], ctrl[test]

        # --- shared across methods and doses: outcome trend of controls ---------
        with timer("fit_outcome"):
            on_ctrl = ctrl_tr == 1
            mu0 = clone(specs["outcome"]).fit(Xtr[on_ctrl], dY[train][on_ctrl])
            resid_te = dY[test] - mu0.predict(Xte)

        if "zhang" in methods:                      # propensity does not depend on d
            with timer("fit_propensity"):
                prop = clone(specs["propensity"]).fit(Xtr, ctrl_tr)
                g_te = np.clip(prop.predict_proba(Xte)[:, 1], clip, 1 - clip)
                if truth is not None:
                    g_tr = np.clip(prop.predict_proba(Xtr)[:, 1], clip, 1 - clip)

        if "autodml" in methods:                    # dictionary does not depend on d
            with timer("dictionary"):
                basis = clone_dictionary(dictionary).fit(Xtr)
                B_tr, B_te = basis.transform(Xtr), basis.transform(Xte)

        for d in d_grid:
            K_tr = kernel_weights(D[train], d, h, kernel)
            K_te = kernel_weights(D[test], d, h, kernel)
            fD = K_tr.mean()                         # kernel density of the dose at d
            a_true = truth(Xte, d, h) if truth is not None else None

            if "zhang" in methods:
                with timer("fit_density"):
                    dens = clone(specs["density"]).fit(Xtr, K_tr)
                    a_te = np.clip(dens.predict(Xte), 0.0, None) / g_te
                _store(pieces[("zhang", d)], K_te, ctrl_te, a_te, resid_te, fD, np.nan)
                if a_true is not None:
                    a_tr = np.clip(dens.predict(Xtr), 0.0, None) / g_tr
                    pieces[("zhang", d)]["diag"].append(_weight_diagnostics(
                        a_te, a_true, ctrl_te, a_tr, K_tr, ctrl_tr, Xs[train]))

            if "autodml" in methods:
                with timer("fit_riesz"):
                    if riesz_cv:
                        rho, c1 = fit_rho_cv(B_tr, K_tr, ctrl_tr, seed=seed)
                    else:
                        rho, c1 = fit_rho(B_tr, K_tr, ctrl_tr), 1.0
                    a_te = B_te @ rho
                    if truncate is not None:
                        a_te = np.clip(a_te, *truncate)
                _store(pieces[("autodml", d)], K_te, ctrl_te, a_te, resid_te, fD, c1)
                if a_true is not None:
                    a_tr = B_tr @ rho if truncate is None else np.clip(B_tr @ rho, *truncate)
                    pieces[("autodml", d)]["diag"].append(_weight_diagnostics(
                        a_te, a_true, ctrl_te, a_tr, K_tr, ctrl_tr, Xs[train]))

    z = norm.ppf(0.5 + level / 2)
    rows = []
    for (method, d), pc in pieces.items():
        att, se = _aggregate(pc, n)
        diag = pd.DataFrame(pc["diag"]).mean().to_dict() if pc["diag"] else {}
        rows.append({**diag, **{
            "method": method, "d": d, "h": h, "att": att, "se": se,
            "ci_low": att - z * se, "ci_high": att + z * se,
            "n_eff": float(sum((k > 0).sum() for k in pc["K"])),   # units inside the kernel window
            "c1": float(np.mean(pc["c1"])) if method == "autodml" else np.nan,
            "a_ctrl_mean": float(np.mean(np.concatenate(pc["a_ctrl"]))),
        }})
    return pd.DataFrame(rows)


def clone_dictionary(dictionary):
    """Fresh, unfitted copy of a Dictionary with the same settings."""
    return Dictionary(dictionary.kind, dictionary.degree, dictionary.n_components)


def _store(pc, K_te, ctrl_te, a_te, resid_te, fD, c1):
    """Save one fold's pieces of the orthogonal score."""
    pc["num"].append((K_te - ctrl_te * a_te) * resid_te)
    pc["K"].append(K_te)
    pc["fD"].append(fD)
    pc["c1"].append(c1)
    pc["a_ctrl"].append(a_te[ctrl_te == 1])


def _weight_diagnostics(a_te, a_true, ctrl_te, a_tr, K_tr, ctrl_tr, Xs_tr, n_cov=10):
    """Quality of one fold's weights.

    Out of sample (test-fold controls):
        w_rmse        root mean squared error against the true weights
        w_max         largest absolute weight
        w_neg_share   share of negative weights
    In sample (training fold, where the weights are fit; the usual way to report
    balancing weights):
        imbalance     mean absolute gap, over the first n_cov covariates (those that
                      drive treatment), between the weighted controls and the
                      kernel-weighted units near d, in standard deviations
        imbalance_raw the same gap with every control weighted equally
    """
    c = ctrl_te == 1
    out = {"w_rmse": float(np.sqrt(np.mean((a_te[c] - a_true[c]) ** 2))),
           "w_max": float(np.abs(a_te[c]).max()),
           "w_neg_share": float((a_te[c] < 0).mean())}
    Z, ct = Xs_tr[:, :n_cov], ctrl_tr == 1
    if K_tr.sum() > 0:
        target = (K_tr[:, None] * Z).mean(0) / K_tr.mean()
        weighted = (ct[:, None] * a_tr[:, None] * Z).mean(0) / K_tr.mean()
        out["imbalance"] = float(np.abs(weighted - target).mean())
        out["imbalance_raw"] = float(np.abs(Z[ct].mean(0) - target).mean())
    return out


def _aggregate(pc, n):
    """Average fold estimates (Zhang 2025, Alg. 1) and the cross-fitted variance (eq. 4.2).

    For fold k:  theta_k = mean(num_k) / fD_k.
    Influence function of the ratio:  (num - theta * K) / fD.
    """
    theta = np.mean([num.mean() / fD for num, fD in zip(pc["num"], pc["fD"])])
    sigma2 = np.mean([np.mean((num - theta * K) ** 2) / fD**2
                      for num, K, fD in zip(pc["num"], pc["K"], pc["fD"])])
    return float(theta), float(np.sqrt(sigma2 / n))
