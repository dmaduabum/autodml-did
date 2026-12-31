"""Machine-learning specifications for the nuisance functions.

Three regressions can be needed, all fit on the training folds only:

    mu_0(X)    = E[dY | X, D = 0]       outcome trend of controls   (both estimators)
    g(X)       = P(D = 0 | X)           control propensity          (Zhang only)
    f_h(d|X)   = E[K_h(D - d) | X]      smoothed conditional density (Zhang only)

Auto-DML replaces g and f_h with the Riesz representer (see riesz.py), so it fits
one learner per fold instead of three.

Every learner runs single-threaded (n_jobs=1): parallelism happens across
Monte Carlo replications, which scales much better than within one forest.
"""

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def learner_specs(name="rf", seed=0):
    """Return {"outcome", "propensity", "density"} learners for a named specification.

    "rf"      Random forests with 200 trees of depth 20, as in Zhang (2025).
    "rf_fast" Random forests with 100 trees, sqrt features and leaves of at least 5:
              much faster, similar accuracy. Good for exploring.
    "lasso"   Cross-validated Lasso / L1-logistic on standardized X.
    "nn"      Two-layer neural networks (64, 32) with early stopping.
    """
    if name == "rf":
        reg = RandomForestRegressor(n_estimators=200, max_depth=20, n_jobs=1, random_state=seed)
        clf = RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=1, random_state=seed)
    elif name == "rf_fast":
        kw = dict(n_estimators=100, max_features="sqrt", min_samples_leaf=5, n_jobs=1, random_state=seed)
        reg, clf = RandomForestRegressor(**kw), RandomForestClassifier(**kw)
    elif name == "lasso":
        reg = make_pipeline(StandardScaler(), LassoCV(cv=5, n_jobs=1, random_state=seed))
        clf = make_pipeline(StandardScaler(), _l1_logistic_cv(seed))
    elif name == "nn":
        kw = dict(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500, random_state=seed)
        reg = make_pipeline(StandardScaler(), MLPRegressor(**kw))
        clf = make_pipeline(StandardScaler(), MLPClassifier(**kw))
    else:
        raise ValueError(f"unknown learner spec '{name}'")
    return {"outcome": reg, "propensity": clf, "density": clone(reg)}


def _l1_logistic_cv(seed):
    """L1-penalized logistic regression with CV, across scikit-learn versions.

    scikit-learn 1.8+ removed `penalty=` from LogisticRegressionCV in favour of
    `l1_ratios=`; older versions only accept `penalty=`.
    """
    common = dict(cv=5, solver="saga", max_iter=2000, n_jobs=1, random_state=seed)
    try:
        return LogisticRegressionCV(l1_ratios=(1.0,), scoring="neg_log_loss", **common)
    except TypeError:
        return LogisticRegressionCV(penalty="l1", **common)
