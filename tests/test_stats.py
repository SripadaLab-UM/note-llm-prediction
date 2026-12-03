# SPDX-License-Identifier: GPL-3.0-or-later
"""Each statistic checked against a second way of computing it."""

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as sp
from sklearn.linear_model import LinearRegression, LogisticRegression

import config
import stats


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    n = 300
    covariates = rng.normal(size=(n, 3))
    x = covariates @ [0.5, 0.2, 0.0] + rng.normal(size=n)
    y = 0.4 * x + covariates @ [0.3, 0.0, 0.6] + rng.normal(size=n)
    return y, x, covariates


def test_partial_r_matches_ols_coefficient(data):
    y, x, covariates = data
    result = stats.partial_r(y, x, covariates)
    fit = sm.OLS(y, sm.add_constant(np.column_stack([x, covariates]))).fit()
    t = fit.tvalues[1]
    assert result["r"] == pytest.approx(np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + fit.df_resid)))
    assert result["p"] == pytest.approx(fit.pvalues[1])


def test_partial_r_without_covariates_is_pearson(data):
    y, x, _ = data
    result = stats.partial_r(y, x)
    pearson = sp.pearsonr(x, y)
    interval = pearson.confidence_interval()
    assert (result["r"], result["p"]) == pytest.approx((pearson.statistic, pearson.pvalue))
    assert (result["lo"], result["hi"]) == pytest.approx((interval.low, interval.high))


def test_partial_r_ignores_an_empty_covariate(data):
    y, x, covariates = data
    absent = np.column_stack([covariates, np.zeros(len(y))])   # a category no one in these rows has
    assert stats.partial_r(y, x, absent) == pytest.approx(stats.partial_r(y, x, covariates))


def test_delta_r2_matches_least_squares(data):
    y, x, covariates = data
    result = stats.delta_r2(y, x, covariates)
    both = np.column_stack([covariates, x])
    assert result["r2_without"] == pytest.approx(LinearRegression().fit(covariates, y).score(covariates, y))
    assert result["r2_with"] == pytest.approx(LinearRegression().fit(both, y).score(both, y))


def test_lrt_matches_log_likelihoods(data):
    y, x, covariates = data
    event = (y > np.median(y)).astype(int)
    absent = np.zeros((len(y), 1))                       # a category no one in these rows has
    X0 = np.column_stack([covariates, absent])
    X1 = np.column_stack([X0, x])
    result = stats.lrt(X0, X1, event)

    def log_likelihood(X):
        model = LogisticRegression(C=np.inf, max_iter=10000, tol=1e-10).fit(X, event)
        p = model.predict_proba(X)[:, 1]
        return np.sum(event * np.log(p) + (1 - event) * np.log(1 - p))

    expected = 2 * (log_likelihood(np.column_stack([covariates, x])) - log_likelihood(covariates))
    assert result["df"] == 1
    assert result["statistic"] == pytest.approx(expected, rel=1e-4)
    assert result["p"] == pytest.approx(sp.chi2.sf(expected, 1), rel=1e-3)


@pytest.fixture
def quick(monkeypatch):
    """Fewer splits, folds and resamples so the AUC tests run in seconds."""
    for name, value in dict(CV_REPEATS=2, INNER_FOLDS=5, PENALTY_GRID=(-4, 2, 7), BOOTSTRAP_RESAMPLES=40).items():
        monkeypatch.setattr(config, name, value)


def _ideation(signal, seed=2, n=400):
    rng = np.random.default_rng(seed)
    covariates = rng.normal(size=(n, 3))
    llm = rng.normal(size=n)
    risk = covariates[:, 0] + signal * llm + rng.normal(size=n)
    return covariates, np.column_stack([covariates, llm]), (risk > 1).astype(int)


def test_auc_gain_finds_a_real_signal(quick):
    result = stats.auc_gain(*_ideation(signal=1.5))
    assert result["gain"] > 0.05 and result["lo"] > 0 and result["p"] < 0.05
    assert result["p"] >= 2 / (config.BOOTSTRAP_RESAMPLES + 1)    # never 0


def test_auc_gain_with_no_signal_includes_zero(quick):
    result = stats.auc_gain(*_ideation(signal=0.0))
    assert result["lo"] <= 0 <= result["hi"]


def test_auc_gain_is_reproducible(quick):
    X0, X1, y = _ideation(signal=0.5)
    assert stats.auc_gain(X0, X1, y) == stats.auc_gain(X0, X1, y)


def test_auc_gain_stops_when_a_left_out_set_has_one_class(quick, monkeypatch):
    monkeypatch.setattr(stats, "cv_auc", lambda X, y, seed: 0.5)
    monkeypatch.setattr(stats, "_fit_predict", lambda X_train, y_train, X_test, groups=None: np.zeros(len(X_test)))
    y = np.zeros(20, int)
    y[0] = 1                                                    # one event: most resamples leave it out
    X = np.zeros((20, 1))
    with pytest.raises(ValueError, match="one outcome class"):
        stats.auc_gain(X, X, y)
