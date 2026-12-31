"""Data-generating process from Zhang (2025, Section 5), with a known ATT(d).

    X ~ N(0.2, Sigma),  Sigma = 1 on the diagonal, 0.1 off it          (p covariates)
    P(D = 0 | X) = logistic(X'gamma),        gamma_j = 0.5 / j^2
    D | D > 0   = dose_mean(X) + V,          V ~ Beta(2, 2),  alpha_j = 0.3 / j^2
    Y_{t-1}(0)  = e1
    Y_t(0)      = Y_{t-1}(0) + X'beta + 1 + e2,   beta_j = 0.5 / j for j <= 6, else 0
    Y_t(d)      = Y_t(0) - 0.5 d^2 + e3            =>  ATT(d) = -0.5 d^2

Parallel trends holds by construction: the untreated trend X'beta + 1 + e2 does
not depend on D once X is fixed.

simulate_panel also has options for the extended simulation study (weak overlap,
a nonlinear trend, bounded covariates, less sparse weights). Their defaults give
exactly the design above.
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


def _coefficients(p, overlap=1.0, decay=2.0):
    """Propensity (gamma), dose (alpha) and trend (beta) coefficients."""
    j = np.arange(1, p + 1)
    gamma = overlap * 0.5 / j**decay        # larger `overlap` factor -> weaker overlap
    alpha = 0.3 / j**decay                  # decay = 1 gives denser propensity/dose models
    beta = np.where(j <= 6, 0.5 / j, 0.0)
    return gamma, alpha, beta


def _covariates(rng, n, p, kind="gaussian"):
    """Equicorrelated covariates with mean 0.2, unit variance and correlation 0.1.

    "gaussian" is Zhang's design. "uniform" uses bounded uniform shocks instead,
    so the dictionary is bounded and P(D = 0 | X) is bounded away from 0 and 1,
    as the theory assumes.
    """
    if kind == "gaussian":
        return _equicorrelated_normal(rng, n, p)
    if kind == "uniform":
        r3 = np.sqrt(3.0)                                   # U(-sqrt3, sqrt3) has variance 1
        common = rng.uniform(-r3, r3, n)[:, None]
        own = rng.uniform(-r3, r3, (n, p))
        return 0.2 + np.sqrt(0.1) * common + np.sqrt(0.9) * own
    raise ValueError("covariates must be 'gaussian' or 'uniform'")


def _trend(X, beta, outcome="linear"):
    """Untreated trend E[Y_t(0) - Y_{t-1}(0) | X]."""
    if outcome == "linear":
        return X @ beta + 1.0
    if outcome == "nonlinear":                              # smooth, with interactions
        return (1.0 + np.sin(np.pi * X[:, 0] / 2) + 0.5 * X[:, 1] ** 2
                + 0.5 * X[:, 2] * X[:, 3] + np.where(X[:, 4] > 0.2, 0.5, -0.5)
                + 0.25 * np.tanh(X[:, 5]))
    raise ValueError("outcome must be 'linear' or 'nonlinear'")


def _dose_mean(X, alpha, dose="zhang"):
    if dose == "zhang":
        return expit(-(X @ alpha))                          # 1 / (1 + exp(X'alpha))
    if dose == "notebook":
        return 0.1 * expit(X @ alpha)
    raise ValueError("dose must be 'zhang' or 'notebook'")


def simulate_panel(n, p=100, seed=0, dose="zhang", overlap=1.0, outcome="linear",
                   covariates="gaussian", decay=2.0):
    """Simulate one two-period panel.

    Parameters
    ----------
    n, p : int
        Sample size and number of covariates.
    seed : int
        Seed. The same seed always gives the same data.
    dose : {"zhang", "notebook"}
        "zhang" uses the paper's dose mean 1 / (1 + exp(X'alpha)), so doses fall in
        (0, 2). "notebook" reproduces the original preliminary notebook's design.
    overlap : float
        Multiplies the propensity coefficients. 1 is Zhang's design; larger values
        push P(D = 0 | X) toward 0 and 1 (weak overlap, large true weights).
    outcome : {"linear", "nonlinear"}
        Shape of the untreated trend. "nonlinear" adds sines, squares, an
        interaction and a step, where flexible learners should help.
    covariates : {"gaussian", "uniform"}
        "uniform" gives a bounded design that satisfies the paper's assumptions.
    decay : float
        Coefficients decay like 1 / j^decay. 2 is Zhang's design; 1 makes the
        propensity and dose models, and hence the true weights, less sparse.

    The defaults reproduce Zhang (2025, Section 5) exactly.

    Returns
    -------
    pandas.DataFrame with columns
        dY   outcome change Y_t - Y_{t-1}
        D    dose (0 for controls)
        ctrl 1 if control (D = 0), else 0
        X_1 ... X_p
    """
    rng = np.random.default_rng(seed)
    gamma, alpha, beta = _coefficients(p, overlap, decay)
    X = _covariates(rng, n, p, covariates)
    ctrl = rng.random(n) < expit(X @ gamma)              # P(D = 0 | X)
    D = np.where(ctrl, 0.0, _dose_mean(X, alpha, dose) + rng.beta(2.0, 2.0, n))
    e1, e2, e3 = rng.standard_normal((3, n))
    y_pre = e1
    y_post_untreated = y_pre + _trend(X, beta, outcome) + e2
    y_post = np.where(ctrl, y_post_untreated, y_post_untreated - 0.5 * D**2 + e3)
    data = pd.DataFrame({"dY": y_post - y_pre, "D": D, "ctrl": ctrl.astype(int)})
    covariates_df = pd.DataFrame(X, columns=[f"X_{k}" for k in range(1, p + 1)])
    return pd.concat([data, covariates_df], axis=1)


def true_riesz_h(X, d, h, dose="zhang", overlap=1.0, decay=2.0, n_grid=201, chunk=5000):
    """True localized weight a_{0,h}(X) = E[K_h(D - d) | X] / P(D = 0 | X).

    Uses the Epanechnikov kernel and integrates the known Beta(2, 2) dose density
    numerically. This is the target of both estimators at bandwidth h.
    """
    from scipy.stats import beta as beta_dist
    gamma, alpha, _ = _coefficients(X.shape[1], overlap, decay)
    u = np.linspace(-1, 1, n_grid)
    K = 0.75 * (1 - u**2)
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):                      # chunks keep memory small
        Xc = X[i:i + chunk]
        g = expit(Xc @ gamma)
        m = _dose_mean(Xc, alpha, dose)
        dens = beta_dist.pdf((d + u[None, :] * h) - m[:, None], 2, 2)
        out[i:i + chunk] = (1 - g) * np.trapezoid(K[None, :] * dens, u, axis=1) / g
    return out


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
