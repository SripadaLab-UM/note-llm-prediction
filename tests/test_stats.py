# SPDX-License-Identifier: GPL-3.0-or-later
"""Each statistic checked against a second way of computing it."""

import numpy as np
import pytest
from joblib import parallel_backend
import statsmodels.api as sm
from scipy import stats as sp
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV
from sklearn.metrics import get_scorer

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
    assert (result["lo"], result["hi"]) == pytest.approx((interval.low, interval.high), abs=1e-6)   # pingouin: 6 dp


def test_partial_r_ignores_an_empty_covariate(data):
    y, x, covariates = data
    absent = np.column_stack([covariates, np.zeros(len(y))])   # a category no one in these rows has
    assert stats.partial_r(y, x, absent) == pytest.approx(stats.partial_r(y, x, covariates))


def test_too_few_rows_for_the_interval_give_blanks(data):
    y, x, covariates = data
    assert np.isfinite(stats.partial_r(y[:4], x[:4])["r"])                  # n = k + 4
    assert np.isnan(stats.partial_r(y[:3], x[:3])["r"]) and stats.partial_r(y[:3], x[:3])["n"] == 3
    assert np.isnan(stats.partial_r(y[:0], x[:0])["r"])
    k = covariates.shape[1]
    assert np.isnan(stats.partial_r(y[:k + 3], x[:k + 3], covariates[:k + 3])["r"])
    constant = np.ones((5, 2))                                              # covariates that never vary count 0
    assert np.isfinite(stats.partial_r(y[:5], x[:5], constant)["r"])
    assert np.isnan(stats.delta_r2(y[:3], x[:3])["delta_r2"])
    assert np.isfinite(stats.delta_r2(y[:4], x[:4])["delta_r2"])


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
    X0 = np.column_stack([covariates, absent, covariates[:, :1]])     # and a column repeated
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
    for name, value in dict(CV_FOLDS=5, CV_REPEATS=2, INNER_FOLDS=3, PENALTY_GRID=(-4, 2, 5), BOOTSTRAP_RESAMPLES=20,
                       JOBS=1).items():
        monkeypatch.setattr(config, name, value)


def _ideation(signal, seed=2, n=400):
    rng = np.random.default_rng(seed)
    covariates = rng.normal(size=(n, 3))
    llm = rng.normal(size=n)
    risk = covariates[:, 0] + signal * llm + rng.normal(size=n)
    return covariates, np.column_stack([covariates, llm]), (risk > 1).astype(int)


def test_auc_gain_finds_a_real_signal(quick):
    result = stats.auc_gain(*_ideation(signal=1.5))
    assert result["gain"] > 0.05 and result["lo"] > 0
    assert result["p"] == pytest.approx(2 / (config.BOOTSTRAP_RESAMPLES + 1))   # every gain above 0; never p = 0


def test_auc_gain_with_no_signal_includes_zero(quick):
    result = stats.auc_gain(*_ideation(signal=0.0))
    assert result["lo"] <= 0 <= result["hi"]


def test_auc_gain_is_reproducible_on_any_number_of_cores(quick, monkeypatch):
    X0, X1, y = _ideation(signal=0.5, n=200)
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 8)
    one = stats.auc_gain(X0, X1, y)
    monkeypatch.setattr(config, "JOBS", 2)
    with parallel_backend("threading"):                         # threads see the patched settings
        assert stats.auc_gain(X0, X1, y) == one


def test_neg_log_loss_equals_scikit_learns():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + rng.normal(size=300) > 1).astype(int)
    for C in (1e-6, 1.0, 1e4):
        model = LogisticRegression(C=C).fit(X, y)
        assert stats.neg_log_loss(model, X, y) == get_scorer("neg_log_loss")(model, X, y)
    ours = LogisticRegressionCV(Cs=np.logspace(-4, 2, 13), cv=5, scoring=stats.neg_log_loss).fit(X, y)
    theirs = LogisticRegressionCV(Cs=np.logspace(-4, 2, 13), cv=5, scoring="neg_log_loss").fit(X, y)
    assert ours.C_ == theirs.C_ and np.array_equal(ours.scores_[1], theirs.scores_[1])


def test_chosen_c_is_on_the_grid(quick):
    _, X1, y = _ideation(signal=1.0, n=300)
    low, high, count = config.PENALTY_GRID
    assert np.isclose(np.logspace(low, high, count), stats.chosen_c(X1, y)).any()


def test_resamples_with_one_class_in_a_training_fold_are_drawn_again(monkeypatch):
    for name, value in dict(CV_FOLDS=3, CV_REPEATS=1, INNER_FOLDS=2, PENALTY_GRID=(-2, 2, 3),
                            BOOTSTRAP_RESAMPLES=20).items():
        monkeypatch.setattr(config, name, value)
    rng = np.random.default_rng(3)
    X0 = rng.normal(size=(60, 2))
    y = np.zeros(60, int)
    y[:4] = 1                                                   # four events
    result = stats.auc_gain(X0, np.column_stack([X0, rng.normal(size=60)]), y)
    assert result["redraws"] > 0 and np.isfinite([result["lo"], result["hi"], result["p"]]).all()


def test_partial_r_when_y_is_a_function_of_x_and_the_covariates():
    rng = np.random.default_rng(7)
    Z, x = rng.normal(size=(50, 2)), rng.normal(size=50)
    for y, sign in ((x.copy(), 1), (-2 * x + Z[:, 0], -1), (3 * x + 1, 1)):
        result = stats.partial_r(y, x, Z)
        assert (result["r"], result["lo"], result["hi"], result["p"]) == (sign, sign, sign, 0.0)
    assert stats.partial_r(x[:6], x[:6], Z[:6])["r"] == 1 and np.isnan(stats.partial_r(x[:5], x[:5], Z[:5])["r"])


def test_partial_r_and_delta_r2_blank_on_the_same_rows():
    rng = np.random.default_rng(8)
    Z, y = rng.normal(size=(50, 2)), rng.normal(size=50)
    nan_y = y.copy()
    nan_y[3] = np.nan
    for yy, x in ((y, np.ones(50)), (y, Z[:, 0]), (nan_y, rng.normal(size=50)), (Z[:, 1].copy(), rng.normal(size=50))):
        assert np.isnan(stats.partial_r(yy, x, Z)["r"]) and np.isnan(stats.delta_r2(yy, x, Z)["delta_r2"])


def test_partial_r_blank_instead_of_an_error_when_a_covariate_nearly_equals_y():
    rng = np.random.default_rng(9)
    Z, x = rng.normal(size=(50, 2)), rng.normal(size=50)
    y = Z[:, 0] + 1e-9 * rng.normal(size=50)
    assert np.isnan(stats.partial_r(y, x, Z)["r"])


def test_helpers_take_no_covariates_and_a_constant_x():
    assert stats.independent(None, 4).shape == (4, 0)
    fit = stats.line(np.ones(5), np.arange(5.0))
    assert np.isfinite([fit["intercept"], fit["slope"]]).all()
