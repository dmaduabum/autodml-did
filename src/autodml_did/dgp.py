"""Data-generating process from Zhang (2025, Section 5), with a known ATT(d).

    X ~ N(0.2, Sigma),  Sigma = 1 on the diagonal, 0.1 off it          (p covariates)
    P(D = 0 | X) = logistic(X'gamma),        gamma_j = 0.5 / j^2
    D | D > 0   = dose_mean(X) + V,          V ~ Beta(2, 2),  alpha_j = 0.3 / j^2
    Y_{t-1}(0)  = e1
    Y_t(0)      = Y_{t-1}(0) + X'beta + 1 + e2,   beta_j = 0.5 / j for j <= 6, else 0
    Y_t(d)      = Y_t(0) - 0.5 d^2 + e3            =>  ATT(d) = -0.5 d^2

Parallel trends holds by construction: the untreated trend X'beta + 1 + e2 does
not depend on D once X is fixed.
"""

import numpy as np
import pandas as pd
from scipy.special import expit


def true_att(d):
    """True ATT(d) = -0.5 d^2 in this design."""
    return -0.5 * np.asarray(d, dtype=float) ** 2


def _equicorrelated_normal(rng, n, p, mean=0.2, rho=0.1):
    """Draw X ~ N(mean, Sigma) with unit variances and common correlation rho."""
    common = rng.standard_normal(n)[:, None]
    own = rng.standard_normal((n, p))
    return mean + np.sqrt(rho) * common + np.sqrt(1.0 - rho) * own


def simulate_panel(n, p=100, seed=0, dose="zhang"):
    """Simulate one two-period panel.

    Parameters
    ----------
    n, p : int
        Sample size and number of covariates.
    seed : int
        Seed. The same seed always gives the same data.
    dose : {"zhang", "notebook"}
        "zhang" uses the paper's dose mean 1 / (1 + exp(X'alpha)), so doses fall in
        (0, 2). "notebook" reproduces the original preliminary.ipynb, which used
        0.1 / (1 + exp(-X'alpha)), so doses fall in (0, 1.1).

    Returns
    -------
    pandas.DataFrame with columns
        dY   outcome change Y_t - Y_{t-1}
        D    dose (0 for controls)
        ctrl 1 if control (D = 0), else 0
        X_1 ... X_p
    """
    rng = np.random.default_rng(seed)
    j = np.arange(1, p + 1)
    gamma, alpha = 0.5 / j**2, 0.3 / j**2
    beta = np.where(j <= 6, 0.5 / j, 0.0)

    X = _equicorrelated_normal(rng, n, p)
    ctrl = rng.random(n) < expit(X @ gamma)              # P(D = 0 | X)

    if dose == "zhang":
        dose_mean = expit(-(X @ alpha))                   # 1 / (1 + exp(X'alpha))
    elif dose == "notebook":
        dose_mean = 0.1 * expit(X @ alpha)
    else:
        raise ValueError("dose must be 'zhang' or 'notebook'")
    D = np.where(ctrl, 0.0, dose_mean + rng.beta(2.0, 2.0, n))

    e1, e2, e3 = rng.standard_normal((3, n))
    y_pre = e1
    y_post_untreated = y_pre + X @ beta + 1.0 + e2
    y_post = np.where(ctrl, y_post_untreated, y_post_untreated - 0.5 * D**2 + e3)

    data = pd.DataFrame({"dY": y_post - y_pre, "D": D, "ctrl": ctrl.astype(int)})
    covariates = pd.DataFrame(X, columns=[f"X_{k}" for k in j])
    return pd.concat([data, covariates], axis=1)


def true_riesz(X, d, dose="zhang"):
    """True reweighting a_0(X) = f_{D|X}(d | X) / P(D = 0 | X) (the h -> 0 limit).

    The conditional density of the dose is P(D > 0 | X) times the Beta(2, 2)
    density of V = d - dose_mean(X). Useful for checking estimated Riesz
    representers against the truth.
    """
    from scipy.stats import beta as beta_dist

    p = X.shape[1]
    j = np.arange(1, p + 1)
    g = expit(X @ (0.5 / j**2))                                   # P(D = 0 | X)
    dose_mean = expit(-(X @ (0.3 / j**2))) if dose == "zhang" else 0.1 * expit(X @ (0.3 / j**2))
    f_d_given_x = (1.0 - g) * beta_dist.pdf(d - dose_mean, 2.0, 2.0)
    return f_d_given_x / g


def covariate_matrix(data):
    """The X_1 ... X_p columns as a float array."""
    return data.filter(regex=r"^X_\d+$").to_numpy(dtype=float)
