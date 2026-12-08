# SPDX-License-Identifier: GPL-3.0-or-later
"""Statistics without a Python package, checked against R: R 4.6.2, cocor 1.1.4, AER 1.2.17, PResiduals 1.0.2
(rms 8.2.1). The R code is in each test's docstring; the data sets are made here and were written to CSV for R."""

import importlib

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import stats

ambient = importlib.import_module("09_ambient")
supplement = importlib.import_module("11_supplement")


def lrt_data():
    rng = np.random.default_rng(10)
    c = rng.normal(size=(300, 2))
    x = rng.normal(size=300)
    y = (rng.random(300) < expit(-0.5 + 0.8 * c[:, 0] - 0.4 * c[:, 1] + 0.5 * x)).astype(int)
    return pd.DataFrame(dict(y=y, c1=c[:, 0], c2=c[:, 1], x=x))


def tobit_data():
    rng = np.random.default_rng(11)
    x, z = rng.normal(size=400), rng.normal(size=400)
    y = np.maximum(8 + 1.5 * x + 1.0 * z + rng.normal(0, 3, 400) - 2, 8.0)
    return pd.DataFrame(dict(y=y, x=x, z=z))


def ordinal_data():
    rng = np.random.default_rng(12)
    z = rng.normal(size=(300, 2))
    level = rng.normal(size=300)
    x = np.digitize(level + 0.5 * z[:, 0] + rng.normal(0, 0.7, 300), [-1.2, -0.4, 0.2, 0.8, 1.5]).astype(float)
    y = np.digitize(level + 0.5 * z[:, 1] + rng.normal(0, 0.9, 300), [0.3, 0.7, 1.0, 1.4, 1.9]).astype(float)
    return pd.DataFrame(dict(x=x, y=y, z1=z[:, 0], z2=z[:, 1]))


def test_lrt_matches_r():
    """anova(glm(y ~ c1 + c2, binomial), glm(y ~ c1 + c2 + x, binomial), test = "LRT")"""
    d = lrt_data()
    result = stats.lrt(d[["c1", "c2"]].to_numpy(), d[["c1", "c2", "x"]].to_numpy(), d["y"].to_numpy())
    assert result["statistic"] == pytest.approx(11.95579742579, rel=1e-9)
    assert result["df"] == 1 and result["p"] == pytest.approx(0.000544776071303573, rel=1e-8)


@pytest.mark.parametrize("r1, r2, n1, n2, p, lo, hi", [
    (0.6, 0.3, 80, 300, 0.00355090424482607, 0.104113126913318, 0.467104018157602),
    (0.1, 0.45, 120, 60, 0.0219916708894554, -0.614242843102707, -0.0509773083269521)])
def test_fisher_difference_matches_cocor(r1, r2, n1, n2, p, lo, hi):
    """cocor.indep.groups(r1, r2, n1 - 5, n2 - 5, test = c("fisher1925", "zou2007")): 5 covariates partialled out."""
    def one(r, n):
        found = stats.partial_r(*_with_r(r, n, 5))
        assert found["r"] == pytest.approx(r) and found["k"] == 5
        return found
    result = ambient.fisher_difference(one(r1, n1), one(r2, n2), 5, 5)
    assert result["p"] == pytest.approx(p, rel=1e-8)
    assert (result["lo"], result["hi"]) == pytest.approx((lo, hi), abs=2e-6)     # pingouin: CI to 6 decimals


def _with_r(r, n, k):
    """y, x and k covariates whose partial r of x and y is exactly r."""
    rng = np.random.default_rng(int(1000 * r) + n)
    Z = rng.normal(size=(n, k))
    design = np.column_stack([np.ones(n), Z])
    resid = lambda v: v - design @ np.linalg.lstsq(design, v, rcond=None)[0]
    a, b = resid(rng.normal(size=n)), resid(rng.normal(size=n))
    b = resid(b - a * (a @ b) / (a @ a))                             # orthogonal to a and to the covariates
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return a, r * a + np.sqrt(1 - r ** 2) * b, Z


def test_tobit_matches_aer():
    """AER::tobit(y ~ x + z, left = 8) and tobit(y ~ z, left = 8): coefficients, log(scale), log-likelihoods."""
    d = tobit_data()
    y = d["y"].to_numpy()
    ll1, estimates, _ = supplement.tobit(y, d[["x", "z"]].to_numpy(), 8.0)
    ll0, _, _ = supplement.tobit(y, d[["z"]].to_numpy(), 8.0)
    assert estimates == pytest.approx([6.02792904379013, 1.9163173748613, 0.898479529544379, 1.08035596431227],
                                      rel=1e-5)
    assert (ll1, ll0) == pytest.approx((-410.027538391946, -450.384066852208), rel=1e-9)


def test_ordinal_partial_spearman_matches_presiduals():
    """PResiduals::partial_Spearman(x | y ~ z1 + z2, fit.x = "orm", fit.y = "orm"), x and y ordered factors."""
    d = ordinal_data()
    Z = d[["z1", "z2"]].to_numpy()
    r = np.corrcoef(supplement.psr(d["x"].to_numpy(), Z), supplement.psr(d["y"].to_numpy(), Z))[0, 1]
    assert r == pytest.approx(0.509057422853845, abs=1e-5)
