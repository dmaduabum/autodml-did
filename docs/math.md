# Auto-DML for Difference-in-Differences with a Continuous Treatment

These notes take the identification result from Zhang (2025) as the starting point , then build the orthogonal score, show that Zhang's DML estimator and Auto-DML share it, and explain how Auto-DML estimates the debiasing term. Each step gives the intuition first, then the math.

---

## 1. Setting and estimand

Each unit $i$ has $W_i = (X_i, D_i, Y_{i,t-1}, Y_{i,t})$ with outcome change $\Delta Y_i = Y_{i,t} - Y_{i,t-1}$. The dose $D$ is $0$ for controls and continuous on $[d_L, d_H]$ for treated units. Under iid sampling, overlap, no anticipation and conditional parallel trends,

$$
ATT(d) := E[Y_t(d) - Y_t(0) \mid D = d]
= E[\Delta Y \mid D = d] - E\!\left[\Delta Y\, \mathbf 1\{D=0\}\, \frac{f_{D|X}(d \mid X)}{f_D(d)\, P(D=0 \mid X)}\right].
$$

Because no unit has $D$ exactly equal to $d$, Zhang replaces the point conditioning with a kernel $K_h(D-d) = K((D-d)/h)/h$:

$$
ATT_h(d) = \frac{1}{f_D(d)}\, E\Big[ \big(K_h(D-d) - \mathbf 1\{D=0\}\, a_0(X)\big)\, \Delta Y \Big],
\qquad a_0(X) := \frac{f_h(d \mid X)}{g(X)},
$$

with $g(X) := P(D=0\mid X)$, $f_h(d\mid X) := E[K_h(D-d)\mid X]$ and $f_D(d) := E[K_h(D-d)]$. The smoothing bias is $ATT(d) - ATT_h(d) = O(h^2)$, so with an undersmoothing bandwidth ($h \propto n^{-1/4}$) it is negligible relative to the standard error.

**Reading $a_0$.** It reweights control units [the comparison group] so that they look like units whose dose is near $d$: a control whose covariates are typical of dose-$d$ units ($f_h$ large) and atypical of controls ($g$ small) gets a large weight.

---

## 2. The orthogonal score

**Intuition.** Plugging machine-learning estimates of $a_0$ and of the control trend straight into the formula above gives first-order bias: small errors in either one move the estimate one-for-one. An orthogonal score is a version of the formula whose first-order sensitivity to *both* nuisance errors is zero, so only the product of the two errors matters.

**Technically.** Let $\mu_0(X) := E[\Delta Y \mid X, D=0]$ [the control group's average outcome change at covariates $X$]. Zhang's score (his eq. 3.8) is

$$
\psi_h(W) = \frac{\big(K_h(D-d) - \mathbf 1\{D=0\}\,a_0(X)\big)\big(\Delta Y - \mu_0(X)\big)}{f_D(d)} - ATT_h(d).
$$

Expanding it shows two pieces:

$$
\underbrace{\frac{K_h(D-d)\,(\Delta Y - \mu_0(X))}{f_D(d)}}_{m(W,\,\mu_0):\ \text{plug-in, linear in } \mu_0}
\;+\;
\underbrace{\frac{-\mathbf 1\{D=0\}\,a_0(X)\,(\Delta Y - \mu_0(X))}{f_D(d)}}_{\alpha_0(W)\,(\Delta Y - \mu_0(X)):\ \text{debiasing term}}.
$$

This is exactly the Auto-DML form of Chernozhukov, Newey and Singh (2022): a moment $m(W,\gamma)$ that is linear in a regression $\gamma$, plus a correction $\alpha_0(W)(\Delta Y - \gamma(X))$, where $\alpha_0$ is the *Riesz representer* of $\gamma \mapsto E[m(W,\gamma)]$.

**Checking that $\alpha_0(W) = -\mathbf 1\{D=0\}\,a_0(X)$ is the Riesz representer.** The part of $E[m(W,\gamma)]$ that depends on $\gamma$ is $-E[K_h(D-d)\gamma(X)]$ (dropping the constant $1/f_D(d)$). For any function $\gamma(X)$,

$$
E[K_h(D-d)\,\gamma(X)] = E\big[f_h(d\mid X)\,\gamma(X)\big]
= E\!\left[g(X)\,\frac{f_h(d\mid X)}{g(X)}\,\gamma(X)\right]
= E\big[\mathbf 1\{D=0\}\, a_0(X)\,\gamma(X)\big],
$$

using iterated expectations twice. So $E[m(W,\gamma)] = E[\alpha_0(W)\gamma(X)]$ with $\alpha_0(W) = -\mathbf 1\{D=0\}a_0(X)$. ✓

**Key consequence.** Since the regression $\mu_0$ is defined on controls only, its estimate must be fit **on control units only**. Fitting it on everyone estimates $E[\Delta Y \mid X]$, which includes treatment effects, and biases every estimator built on this score.

---

## 3. Two ways to estimate $a_0$

Both estimators use the same score and the same $\hat\mu_0$. They differ only in $\hat a$.

### Zhang (2025): estimate the pieces, then divide

$$
\hat a(X) = \frac{\hat f_h(d\mid X)}{\hat g(X)},
$$

where $\hat f_h$ regresses the kernel weights $K_h(D_i-d)$ on $X_i$ and $\hat g$ is a classifier for $\mathbf 1\{D=0\}$. This needs **two extra ML fits per fold**, and dividing by an estimated propensity is unstable when $\hat g$ is small, so estimates are clipped (here $\hat g \in [0.01, 0.99]$).

### Auto-DML: learn $a_0$ directly as a balancing problem

**Intuition.** We never need $f_h$ or $g$ separately, only their ratio, and only through how it reweights controls. Auto-DML finds weights on the controls that make the weighted controls match the kernel-weighted dose-$d$ units on a list of covariate functions $b(X)$. Nothing is inverted.

**Technically.** Approximate $a_0(X) \approx b(X)'\rho$ with a dictionary $b(X)$. The best approximation in the controls' $L^2$ norm solves

$$
\min_\rho\; E\big[\mathbf 1\{D=0\}\,(a_0(X) - b(X)'\rho)^2\big]
= \text{const} - 2\rho' \underbrace{E[\mathbf 1\{D=0\}\,a_0(X)\,b(X)]}_{=\,E[K_h(D-d)\,b(X)] \text{ by §2}} + \rho' E[\mathbf 1\{D=0\}\, b(X)b(X)']\rho .
$$

The unknown $a_0$ has disappeared, leaving observable moments. With a Lasso penalty,

$$
\hat\rho = \arg\min_\rho\; \rho'\hat G\rho - 2\rho'\hat M + 2 r_L \sum_j \hat\psi_j |\rho_j|,
\qquad
\hat G = \tfrac1n\sum_i \mathbf 1\{D_i=0\}\, b(X_i)b(X_i)', \quad
\hat M = \tfrac1n\sum_i K_h(D_i-d)\, b(X_i).
$$

The first-order condition, $|\hat G\hat\rho - \hat M|_\infty \le r_L$, says exactly that the $\hat a$-weighted controls approximately match the kernel-weighted near-$d$ units on every dictionary function: a covariate-balancing property.

**How the "columns" are handled (following Klosin 2021).** The dictionary contains functions of $X$ only. The kernel localization and the control indicator do *not* become extra columns (for example, $b(X)\times\mathbf 1\{D=0\}$ or $b(X)\times K_h$). They enter through the two moment matrices: $K_h$ weights $\hat M$, and $\mathbf 1\{D=0\}$ weights $\hat G$. Klosin's dose-response version has the same structure with the roles swapped ($\hat M = E_n[b(X)]$, $\hat Q = E_n[K_h(T-t)\, b(X)b(X)']$). This keeps the dictionary small: the default here is $[1, X_j, X_j^2]$ (201 columns for $p=100$). The option `Dictionary("poly", degree=3, n_components=10)` reproduces the 10-principal-component cubic basis from `preliminary.ipynb`.

**Penalty.** Following Chernozhukov, Newey and Singh (2022, Appendix A.1):

1. Initialize $\hat\rho$ by least squares on a small sub-dictionary.
2. Repeat up to 10 times: set loadings $\hat\psi_j = \sqrt{E_n[(\mathbf 1\{D=0\}\, b_j(X)\, b(X)'\hat\rho - K_h(D-d)\, b_j(X))^2]} + 0.2$ (the intercept's loading is multiplied by $c_3 = 0.1$), set $r_L = \frac{c_1}{\sqrt n}\Phi^{-1}\!\big(1 - \frac{c_2}{2p}\big)$ with $c_2 = 0.1$, and re-solve the Lasso from the previous $\hat\rho$.
3. Optionally choose $c_1 \in \{1.25, 1, 0.75, 0.5\}$ by cross-validating the Riesz loss $E_n[-2K_h(D-d)\,\hat a(X) + \mathbf 1\{D=0\}\,\hat a(X)^2]$ (`riesz_cv=True`, the default).

**Computation.** The Lasso is solved by writing $\hat G = A'A$ and $\hat M = A'y$, so the objective becomes an ordinary Lasso $\|y - A\rho\|^2$ on $p$ "rows", solved by scikit-learn's compiled coordinate descent with warm starts. With 201 columns this takes milliseconds.

**What Auto-DML saves.** Per fold it fits one ML model ($\hat\mu_0$) and one small Lasso, instead of three ML models ($\hat\mu_0$, $\hat g$, $\hat f_h$). Only $\hat f_h$ and $\hat\rho$ depend on $d$, so estimating a whole ATT curve costs Auto-DML one Lasso per dose, but costs Zhang one ML fit per dose.

---

## 4. Cross-fitting, estimate and variance

Split the sample into $K = 5$ folds $I_1, \dots, I_K$. For fold $k$, fit every nuisance on the other folds and evaluate on $I_k$:

$$
\widehat{ATT}_k(d) = \frac{\frac{1}{|I_k|}\sum_{i\in I_k}\big(K_h(D_i-d) - \mathbf 1\{D_i=0\}\,\hat a_k(X_i)\big)\big(\Delta Y_i - \hat\mu_{0,k}(X_i)\big)}{\hat f_{D,k}(d)},
\qquad
\widehat{ATT}(d) = \frac1K\sum_k \widehat{ATT}_k(d),
$$

where $\hat f_{D,k}(d)$ is the kernel density estimate from the training folds.

**Variance.** Write $N_i$ for unit $i$'s score numerator. Because the estimator is a ratio, its influence function is $(N_i - \widehat{ATT}\cdot K_h(D_i-d))/\hat f_D(d)$ (Zhang 2025, eq. 4.2), so

$$
\hat\sigma^2 = \frac1K\sum_k \frac{1}{|I_k|}\sum_{i\in I_k}\frac{\big(N_i - \widehat{ATT}\,K_h(D_i-d)\big)^2}{\hat f_{D,k}(d)^2},
\qquad
\widehat{SE} = \sqrt{\hat\sigma^2/n},
$$

with 95% intervals $\widehat{ATT} \pm 1.96\,\widehat{SE}$. Since $K_h$ scales like $1/h$, $\widehat{SE}$ shrinks at the rate $1/\sqrt{nh}$, slower than $1/\sqrt n$: the parameter is a point on a curve.

**Bandwidth.** $h = 1.06\,\hat\sigma_{D\mid D>0}\, n^{-1/4}$ (Zhang 2025), using the Epanechnikov kernel by default. Klosin (2021) argues for a Gaussian kernel to avoid implicit trimming; it is available as `kernel="gaussian"`.

---

## References

- Chernozhukov, V., Newey, W. K., and Singh, R. (2022). Automatic debiased machine learning of causal and structural effects. *Econometrica*, 90(3).
- Klosin, S. (2021). Automatic double machine learning for continuous treatment effects. arXiv:2104.10334.
- Zhang, L. Z. (2025). Continuous difference-in-differences with double/debiased machine learning. arXiv:2408.10509.
- Callaway, B., Goodman-Bacon, A., and Sant'Anna, P. H. C. (2025). Difference-in-differences with a continuous treatment. arXiv:2107.02637.
- Colangelo, K., and Lee, Y.-Y. (2026). Double debiased machine learning nonparametric inference with continuous treatments. *Journal of Business & Economic Statistics*, 44(1).
