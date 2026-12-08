# SPDX-License-Identifier: GPL-3.0-or-later
"""Statistics used by the analysis steps."""

import itertools

import numpy as np
import pandas as pd
import pingouin
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit
from sklearn import config_context
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.parallel import Parallel, delayed

import config

pingouin.options["round.column.CI95"] = None     # no display rounding to 2 decimals (the CI keeps 6)


def _design(covariates, n):
    """Intercept plus the covariate columns (none if `covariates` is None)."""
    if covariates is None:
        return np.ones((n, 1))
    covariates = np.asarray(covariates, float)
    return np.column_stack([np.ones(n), covariates[:, None] if covariates.ndim == 1 else covariates])


def independent(X, n):
    """The columns of X that add to the rank of an intercept plus the columns before them: constant and collinear
    columns (a category absent from these rows, or two that coincide) are dropped."""
    if n == 0 or X is None:
        return np.zeros((n, 0))
    keep = np.ones((n, 1))
    for column in np.asarray(X, float).reshape(n, -1).T:
        trial = np.column_stack([keep, column])
        if np.linalg.matrix_rank(trial) > np.linalg.matrix_rank(keep):
            keep = trial
    return keep[:, 1:]


def line(x, y) -> dict:
    """Least-squares line of y on x (statsmodels OLS): intercept, slope, residual SD, and the mean and sum of squares
    of x."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    fit = sm.OLS(y, sm.add_constant(x, has_constant="add")).fit()
    return dict(intercept=float(fit.params[0]), slope=float(fit.params[1]), x_mean=x.mean(),
                x_ss=((x - x.mean()) ** 2).sum(), residual_sd=float(np.sqrt(fit.scale)), n=len(x))


def _estimable(y, x, covariates, n):
    """Independent covariate columns, and whether partial_r and delta_r2 can be computed: every value finite,
    n > k + 3, and x and y each add to the covariates."""
    values = [np.asarray(v, float) for v in (y, x)] + ([] if covariates is None else [np.asarray(covariates, float)])
    if not all(np.isfinite(v).all() for v in values):
        return None, 0, False
    Z = independent(covariates, n)
    k = Z.shape[1]
    adds = all(independent(np.column_stack([Z, v]), n).shape[1] > k for v in (x, y))
    return Z, k, n > k + 3 and adds


def partial_r(y, x, covariates=None):
    """Partial r of x and y given the covariates (pingouin.partial_corr: p with df n - 2 - k, Fisher 95% CI); plain r
    without covariates (pingouin.corr). k = independent covariate columns. Blank unless every value is finite,
    n > k + 3 and x and y each add to the covariates. r = 1 or -1 (p 0, CI that value) when y adds nothing to the
    covariates and x."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    Z, k, ok = _estimable(y, x, covariates, n)
    blank = dict(r=np.nan, p=np.nan, lo=np.nan, hi=np.nan, n=n, k=k)
    if not ok:
        return blank
    if independent(np.column_stack([Z, x, y]), n).shape[1] == k + 1:              # pingouin's inverse is singular
        sign = float(np.sign(sm.OLS(y, np.column_stack([np.ones(n), Z, x])).fit().params[-1]))
        return dict(r=sign, p=0.0, lo=sign, hi=sign, n=n, k=k)
    try:
        if k == 0:
            result = pingouin.corr(x, y).iloc[0]
        else:
            names = [f"z{i}" for i in range(k)]
            frame = pd.DataFrame(np.column_stack([y, x, Z]), columns=["y", "x", *names])
            result = pingouin.partial_corr(frame, x="x", y="y", covar=names).iloc[0]
    except ValueError:                                  # a covariate within 1e-8 of x or y, not identical
        return blank
    lo, hi = result["CI95"]
    return dict(r=float(result["r"]), p=float(result["p_val"]), lo=float(lo), hi=float(hi), n=n, k=k)


def delta_r2(y, x, covariates=None):
    """R^2 of OLS of y on the covariates, without and with x, on the same rows; blank where partial_r is."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    Z, _, ok = _estimable(y, x, covariates, len(y))
    if not ok:
        return dict(r2_without=np.nan, r2_with=np.nan, delta_r2=np.nan)
    design = np.column_stack([np.ones(len(y)), Z])
    without = sm.OLS(y, design).fit().rsquared
    with_x = sm.OLS(y, np.column_stack([design, x])).fit().rsquared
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
    """scikit-learn's neg_log_loss for a binary model, without its validation overhead (same clipping): 3.5 times
    faster in step 08."""
    p = np.clip(expit(X @ model.coef_.ravel() + model.intercept_), np.finfo(float).eps, 1 - np.finfo(float).eps)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _logistic(cv):
    """L2 logistic regression on standardized predictors, C chosen by inner cross-validation on log-loss."""
    low, high, count = config.PENALTY_GRID
    model = LogisticRegressionCV(Cs=np.logspace(low, high, count), cv=cv, scoring=neg_log_loss, max_iter=5000,
                                 l1_ratios=(0.0,), use_legacy_attributes=False)
    return make_pipeline(StandardScaler(), model)


def _inner_folds(groups=False):
    """Inner folds for choosing C. With `groups`, the copies of one participant in a bootstrap resample stay together
    (the groups reach the folds through scikit-learn's metadata routing)."""
    splitter = StratifiedGroupKFold if groups else StratifiedKFold
    return splitter(config.INNER_FOLDS, shuffle=True, random_state=config.SEED)


def chosen_c(X, y):
    """C that inner cross-validation picks on all rows."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    return float(_logistic(_inner_folds()).fit(X, y)[-1].C_)


def cv_auc(X, y, seed, groups=None):
    """AUC of out-of-fold predicted probabilities (scikit-learn cross_val_predict) from one stratified split into
    config.CV_FOLDS folds. `groups` keeps the copies of one participant in a bootstrap resample in the same fold."""
    if groups is None:
        folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=seed)
        p = cross_val_predict(_logistic(_inner_folds()), X, y, cv=folds, method="predict_proba")
    else:
        folds = StratifiedGroupKFold(config.CV_FOLDS, shuffle=True, random_state=seed)
        with config_context(enable_metadata_routing=True):
            p = cross_val_predict(_logistic(_inner_folds(groups=True)), X, y, cv=folds, method="predict_proba",
                                  params={"groups": groups})
    return float(roc_auc_score(y, p[:, 1]))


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


def lrt(X0, X1, y):
    """Likelihood-ratio test of the columns X1 adds to X0 in unpenalized logistic regression: statistic, df, p.
    Tests the added coefficients rather than the AUC change (Pepe et al. 2013, Stat Med 32:1467)."""
    f0, f1 = (sm.Logit(y, np.column_stack([np.ones(len(y)), independent(X, len(y))])).fit(disp=0) for X in (X0, X1))
    statistic = 2 * (f1.llf - f0.llf)
    df = int(f1.df_model - f0.df_model)
    return dict(statistic=float(statistic), df=df, p=float(stats.chi2.sf(statistic, df)))
