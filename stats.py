# SPDX-License-Identifier: GPL-3.0-or-later
"""Statistics used by the analysis steps."""

import itertools

import numpy as np
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.parallel import Parallel, delayed

import config


def _design(covariates, n):
    """Intercept plus the covariate columns (none if `covariates` is None)."""
    if covariates is None:
        return np.ones((n, 1))
    covariates = np.asarray(covariates, float)
    return np.column_stack([np.ones(n), covariates[:, None] if covariates.ndim == 1 else covariates])


def _rank(Z):
    """Number of independent covariate columns in a design with intercept (0 for no rows)."""
    return np.linalg.matrix_rank(Z) - 1 if len(Z) else 0


def fisher_ci(r, n, k):
    """95% CI of a correlation by Fisher z, with k covariates partialled out: tanh(atanh(r) ± z / sqrt(n - 3 - k))."""
    half = stats.norm.ppf(0.975) / np.sqrt(n - 3 - k)
    return float(np.tanh(np.arctanh(r) - half)), float(np.tanh(np.arctanh(r) + half))


def line(x, y) -> dict:
    """Least-squares line of y on x, with what its 95% confidence band needs (mean and sum of squares of x, residual
    SD, n)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    residual_sd = np.sqrt(((y - intercept - slope * x) ** 2).sum() / (len(x) - 2))
    return dict(intercept=intercept, slope=slope, x_mean=x.mean(), x_ss=((x - x.mean()) ** 2).sum(),
                residual_sd=residual_sd, n=len(x))


def band(fit: dict, x):
    """The line at x and the half-width of its 95% confidence band (mean prediction)."""
    x = np.asarray(x, dtype=float)
    half = (stats.t.ppf(0.975, fit["n"] - 2) * fit["residual_sd"]
            * np.sqrt(1 / fit["n"] + (x - fit["x_mean"]) ** 2 / fit["x_ss"]))
    return fit["intercept"] + fit["slope"] * x, half


def partial_r(y, x, covariates=None):
    """Partial r of x and y given the covariates (correlation of OLS residuals; plain r without covariates), with
    p (df = n - 2 - k) and Fisher 95% CI; k = independent covariate columns. Blank if n <= k + 3."""
    n = len(y)
    Z = _design(covariates, n)
    k = _rank(Z)
    if n <= k + 3:
        return dict(r=np.nan, p=np.nan, lo=np.nan, hi=np.nan, n=n)
    rx, ry = sm.OLS(x, Z).fit().resid, sm.OLS(y, Z).fit().resid
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = n - 2 - k
    p = float(2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r ** 2)), df))
    lo, hi = fisher_ci(r, n, k)
    return dict(r=r, p=p, lo=lo, hi=hi, n=n)


def delta_r2(y, x, covariates=None):
    """R^2 of OLS of y on the covariates, without and with x, on the same rows; blank where partial_r is."""
    Z = _design(covariates, len(y))
    if len(y) <= _rank(Z) + 3:
        return dict(r2_without=np.nan, r2_with=np.nan, delta_r2=np.nan)
    without = sm.OLS(y, Z).fit().rsquared
    with_x = sm.OLS(y, np.column_stack([Z, x])).fit().rsquared
    return dict(r2_without=float(without), r2_with=float(with_x), delta_r2=float(with_x - without))


def interaction(y, x, group, covariates=None):
    """OLS of y on the covariates, x, group (0/1) and x * group: the x * group coefficient with 95% CI and p. Blank
    if any value is not finite, x * group adds nothing to the other columns (one group only) or n is not above their
    rank + 1."""
    y, x, group = (np.asarray(values, float) for values in (y, x, group))
    n = len(y)
    X = np.column_stack([_design(covariates, n), x, group, x * group])
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        return dict(coef=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=n)
    rank = np.linalg.matrix_rank(X)
    if rank == np.linalg.matrix_rank(X[:, :-1]) or n <= rank + 1:
        return dict(coef=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=n)
    fit = sm.OLS(y, X).fit()
    lo, hi = fit.conf_int()[-1]
    return dict(coef=float(fit.params[-1]), lo=float(lo), hi=float(hi), p=float(fit.pvalues[-1]), n=n)


def neg_log_loss(model, X, y):
    """scikit-learn's neg_log_loss for a binary model, without its validation overhead (same clipping)."""
    p = np.clip(expit(X @ model.coef_.ravel() + model.intercept_), np.finfo(float).eps, 1 - np.finfo(float).eps)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _logistic(cv):
    """L2 logistic regression on standardized predictors, C chosen by inner cross-validation on log-loss."""
    low, high, count = config.PENALTY_GRID
    model = LogisticRegressionCV(Cs=np.logspace(low, high, count), cv=cv, scoring=neg_log_loss, max_iter=5000,
                                 l1_ratios=(0.0,), use_legacy_attributes=False)
    return make_pipeline(StandardScaler(), model)


def _inner_folds(X, y, groups=None):
    """Inner folds for choosing C. `groups` keeps the copies of one participant in a bootstrap resample together."""
    if groups is None:
        return StratifiedKFold(config.INNER_FOLDS, shuffle=True, random_state=config.SEED)
    folds = StratifiedGroupKFold(config.INNER_FOLDS, shuffle=True, random_state=config.SEED)
    return list(folds.split(X, y, groups))


def _fit_predict(X_train, y_train, X_test, groups=None):
    """Fit on the training rows and return predicted probabilities for the test rows."""
    return _logistic(_inner_folds(X_train, y_train, groups)).fit(X_train, y_train).predict_proba(X_test)[:, 1]


def chosen_c(X, y):
    """C that inner cross-validation picks on all rows."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    return float(_logistic(_inner_folds(X, y)).fit(X, y)[-1].C_)


def cv_auc(X, y, seed, groups=None):
    """AUC of out-of-fold predicted probabilities from one stratified split into config.CV_FOLDS folds. `groups`
    keeps the copies of one participant in a bootstrap resample in the same fold."""
    p = np.empty(len(y))
    if groups is None:
        folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=seed).split(X, y)
    else:
        folds = StratifiedGroupKFold(config.CV_FOLDS, shuffle=True, random_state=seed).split(X, y, groups)
    for train, test in folds:
        p[test] = _fit_predict(X[train], y[train], X[test], None if groups is None else groups[train])
    return float(roc_auc_score(y, p))


def _resample_gain(X0, X1, y, b):
    """AUC gain on bootstrap resample b of participants, averaged over config.CV_REPEATS splits as in auc_gain, and
    the number of redraws: a resample whose folds leave a training set with one outcome class (possible when few
    participants have the event) is drawn again."""
    seeds = range(config.SEED, config.SEED + config.CV_REPEATS)
    for redraws in itertools.count():
        drawn = np.random.default_rng([config.SEED, b, redraws]).integers(0, len(y), len(y))
        try:
            return float(np.mean([cv_auc(X1[drawn], y[drawn], s, drawn) - cv_auc(X0[drawn], y[drawn], s, drawn)
                                  for s in seeds])), redraws
        except ValueError as error:
            if "class" not in str(error):
                raise


def auc_gain(X0, X1, y):
    """Cross-validated AUC without (X0) and with (X1) the LLM score, mean of config.CV_REPEATS splits. 95% CI and
    p of the gain by bootstrapping participants and repeating the cross-validation on each resample."""
    X0, X1, y = np.asarray(X0, float), np.asarray(X1, float), np.asarray(y, int)
    seeds = range(config.SEED, config.SEED + config.CV_REPEATS)
    point = Parallel(n_jobs=config.JOBS)(delayed(cv_auc)(X, y, s) for X in (X0, X1) for s in seeds)
    without = float(np.mean(point[:config.CV_REPEATS]))
    with_llm = float(np.mean(point[config.CV_REPEATS:]))
    results = Parallel(n_jobs=config.JOBS)(delayed(_resample_gain)(X0, X1, y, b)
                                           for b in range(config.BOOTSTRAP_RESAMPLES))
    gains = np.array([gain for gain, _ in results])
    lo, hi = np.percentile(gains, [2.5, 97.5])
    p = min(1.0, 2 * (min(np.sum(gains <= 0), np.sum(gains >= 0)) + 1) / (len(gains) + 1))
    return dict(auc_without=without, auc_with=with_llm, gain=with_llm - without, lo=float(lo), hi=float(hi),
                p=float(p), n=len(y), events=int(y.sum()), redraws=sum(r for _, r in results))


def _independent(X, n):
    """Intercept plus each column of X that adds to the rank: constant and collinear columns (a category absent from
    these rows, or two that coincide) are dropped."""
    keep = np.ones((n, 1))
    for column in np.asarray(X, float).T:
        trial = np.column_stack([keep, column])
        if np.linalg.matrix_rank(trial) > np.linalg.matrix_rank(keep):
            keep = trial
    return keep


def lrt(X0, X1, y):
    """Likelihood-ratio test of the columns X1 adds to X0 in unpenalized logistic regression: statistic, df, p.
    Tests the added coefficients rather than the AUC change (Pepe et al. 2013, Stat Med 32:1467)."""
    f0, f1 = (sm.Logit(y, _independent(X, len(y))).fit(disp=0) for X in (X0, X1))
    statistic = 2 * (f1.llf - f0.llf)
    df = int(f1.df_model - f0.df_model)
    return dict(statistic=float(statistic), df=df, p=float(stats.chi2.sf(statistic, df)))
