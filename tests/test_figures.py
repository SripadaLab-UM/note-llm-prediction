# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 10 on small hand-made step outputs."""

import importlib

import numpy as np
import pandas as pd
import pytest

import config

step = importlib.import_module("10_figures")
QUESTIONNAIRES = list(step.QUESTIONNAIRES)


def _outputs(folder):
    est = dict(n=100, r=0.3, lo=0.1, hi=0.5, p=0.01)
    pd.DataFrame([dict(sample=s, questionnaire=q, wave=w, covariates=c, **est)
                  for s in ("analysis", "baseline before the note") for q in QUESTIONNAIRES for w in step.WAVES
                  for c in ("own baseline", "+ demographics")]).to_csv(folder / "prediction.csv", index=False)
    pd.DataFrame([dict(version=v, questionnaire=q, score="item sum", **est,
                       **{f"{k}_adjusted": val for k, val in est.items()})
                  for v in step.VERSIONS for q in QUESTIONNAIRES]).to_csv(folder / "concurrent.csv", index=False)
    pd.DataFrame([dict(questionnaire=q, bin=d, n=10, self_report=d, llm=d / 2, llm_lo=d / 2 - 1,
                       llm_hi=d / 2 + 1, fit_intercept=0, fit_slope=0.5,
                       fit_x_mean=5.5, fit_x_ss=82.5, fit_residual_sd=1) for q in QUESTIONNAIRES for d in range(1, 11)]).to_csv(
        folder / "concurrent_bins.csv", index=False)
    pd.DataFrame([dict(questionnaire=q, line=line, band=band, median_weeks=(low + 10) / 7, n=n, r=0.2, lo=0.05,
                       hi=0.35, p=0.01)
                  for q in QUESTIONNAIRES for line, n in (("note", 80), ("baseline survey", 90))
                  for band, (low, _) in config.HORIZON_BANDS.items()]).to_csv(folder / "horizon.csv", index=False)
    pd.DataFrame([dict(group=g, wave=w, n=300, events=40, auc_without=0.7, auc_with=0.75, gain=0.05, lo=0.01,
                       hi=0.09, p=0.02, lrt_p=0.01) for g in ("all", "no ideation at baseline") for w in step.WAVES]).to_csv(
        folder / "ideation.csv", index=False)
    pd.DataFrame([dict(sample="analysis", characteristic="Participants", category="", n=100),
                  dict(sample="analysis", characteristic="Age, y", category="", n=100, mean=35.2, sd=14.9)]).to_csv(
        folder / "table1.csv", index=False)


def test_each_figure_and_its_data(tmp_path, monkeypatch):
    _outputs(tmp_path)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path / "results")])
    step.main()
    results = tmp_path / "results"
    for name in ("figure1", "figure1b", "figure2", "figure3", "figure4"):
        assert (results / f"{name}.png").stat().st_size > 0
    assert not (results / "efigure1.png").exists()                  # step 09 outputs absent: skipped
    figure1 = pd.read_csv(results / "figure1_data.csv")
    assert set(figure1["covariates"]) == {"+ demographics"} and len(figure1) == 2 * 4 * 2
    figure1b = pd.read_csv(results / "figure1b_data.csv")             # baseline bands under 100 people: not drawn
    assert set(figure1b["line"]) == {"note"} and len(figure1b) == 4 * len(config.HORIZON_BANDS)
    assert len(pd.read_csv(results / "figure2_data.csv")) == 40
    assert len(pd.read_csv(results / "figure4_data.csv")) == 4
    tables = (results / "tables.md").read_text()
    assert "PHQ-9 | 100 | 0.30 [0.10, 0.50]" in tables
    assert "| Participants | 100 |" in tables and "| Age, y, mean (SD) | 35.2 (14.9) |" in tables
    assert config.PRIMARY_VERSION in step.VERSIONS


def test_bins_keep_ties_together_and_carry_the_fit(monkeypatch):
    step06 = importlib.import_module("06_concurrent_validity")
    own = pd.Series([8.0] * 40 + list(range(9, 69)), index=[f"p{i}" for i in range(100)])
    llm = 2 + 0.5 * own
    people = pd.DataFrame({"visit": "v", "x_baseline": own})
    scores = pd.DataFrame({"person": own.index, "visit": "v", "version": config.PRIMARY_VERSION,
                           "questionnaire": "phq9", "item_sum": llm.to_numpy()})
    monkeypatch.setattr(step06, "prepare", lambda sample, tables: (people, scores))
    monkeypatch.setattr(step06, "column", lambda frame, name: frame["x_baseline"])
    monkeypatch.setattr(step06.schema, "QUESTIONNAIRES", ["phq9"])
    bins = step06.bins(None, None)
    assert bins["bin"].is_unique and (bins["self_report"] == 8).sum() == 1      # the 40 tied people: one bin
    assert bins["n"].sum() == 100
    assert bins["fit_slope"].iloc[0] == pytest.approx(0.5) and bins["fit_intercept"].iloc[0] == pytest.approx(2)
    assert bins["fit_x_mean"].iloc[0] == pytest.approx(own.mean()) and bins["fit_residual_sd"].iloc[0] == pytest.approx(0)


def test_points_version_goes_to_the_outputs_folder(tmp_path, monkeypatch):
    _outputs(tmp_path)
    step06 = importlib.import_module("06_concurrent_validity")
    rng = np.random.default_rng(0)
    own = pd.Series(rng.integers(0, 27, 60).astype(float))
    both = pd.DataFrame({"own": own, "llm": 1 + 0.5 * own + rng.normal(0, 1, 60)})
    monkeypatch.setattr(step06, "pairs", lambda sample, tables: {q: both for q in QUESTIONNAIRES})
    monkeypatch.setattr(step, "read_inputs", lambda folder, names: {})
    pd.DataFrame({"person": ["p"]}).to_csv(tmp_path / "sample.csv", index=False)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path / "results"), "--points", "in"])
    step.main()
    assert (tmp_path / "figure2_points.png").stat().st_size > 0
    assert not (tmp_path / "results" / "figure2_points.png").exists()


def test_line_band_matches_statsmodels():
    import statsmodels.api as sm
    import stats
    rng = np.random.default_rng(1)
    x = rng.integers(0, 27, 300).astype(float)
    y = 3 + 0.5 * x + rng.normal(0, 3, 300)
    grid = np.array([0.0, 10, 26])
    low = sm.OLS(y, sm.add_constant(x)).fit().get_prediction(sm.add_constant(grid)).conf_int()[:, 0]
    line, half = stats.band(stats.line(x, y), grid)
    assert np.allclose(line - half, low)


def test_points_refused_when_results_is_the_outputs_folder(tmp_path, monkeypatch):
    _outputs(tmp_path)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path), "--points", "in"])
    with pytest.raises(SystemExit):
        step.main()
    assert not (tmp_path / "figure2_points.png").exists()


def test_figure4_axis_holds_every_auc(tmp_path):
    ideation = pd.DataFrame([dict(group="all", wave="week6", n=300, events=40, auc_without=0.34, auc_with=0.97,
                                  gain=0.63, lo=0.5, hi=0.7, p=0.01, lrt_p=0.01)])
    step.style()
    captured = {}
    original = step.save
    step.save = lambda fig, data, results, name: captured.update(xlim=fig.axes[0].get_xlim())
    try:
        step.figure4(ideation, tmp_path)
    finally:
        step.save = original
    assert captured["xlim"][0] < 0.34 and captured["xlim"][1] > 0.97


def _figure(draw, *args):
    """Run a figure function, returning its first axes instead of saving."""
    step.style()
    captured = {}
    original = step.save
    step.save = lambda fig, data, results, name: captured.update(ax=fig.axes[0], fig=fig)
    try:
        draw(*args)
    finally:
        step.save = original
    return captured


def test_figure3_without_the_raw_version(tmp_path):
    est = dict(n=100, r=0.3, lo=0.1, hi=0.5, p=0.01)
    concurrent = pd.DataFrame([dict(version=config.PRIMARY_VERSION, questionnaire=q, score="item sum", **est)
                               for q in QUESTIONNAIRES])
    assert _figure(step.figure3, concurrent, tmp_path)["ax"] is not None


def test_figure3_y_axis_from_zero_to_point_eight(tmp_path):
    def limits(lo):
        est = dict(n=100, r=0.5, lo=lo, hi=0.6, p=0.01)
        concurrent = pd.DataFrame([dict(version=v, questionnaire=q, score="item sum", **est)
                                   for v in step.VERSIONS for q in QUESTIONNAIRES])
        return _figure(step.figure3, concurrent, tmp_path)["ax"].get_ylim()
    assert limits(0.4) == pytest.approx((0, 0.8))
    assert limits(-0.1)[0] < -0.1


def test_figure3_band_label_table_rules_and_minus_signs(tmp_path):
    concurrent = pd.DataFrame([dict(version=v, questionnaire=q, score="item sum", n=100, r=0.6 if v == "raw" else 0.5,
                                    lo=0.4, hi=0.7, p=0.01) for v in step.VERSIONS for q in QUESTIONNAIRES])
    fig = _figure(step.figure3, concurrent, tmp_path)["fig"]
    cells = fig.axes[1].tables[0].get_celld()
    last = max(row for row, _ in cells)
    assert {cells[0, c].visible_edges for c in range(4)} == {cells[last, c].visible_edges for c in range(4)} == {"B"}
    assert cells[1, 3].get_text().get_text() == "\u2212.10"
    assert "Primary" in [text.get_text() for text in fig.axes[0].texts]


def test_figure4_star_on_the_with_score_point_when_it_is_lower(tmp_path):
    ideation = pd.DataFrame([dict(group="all", wave="week6", n=300, events=40, auc_without=0.8, auc_with=0.7,
                                  gain=-0.1, lo=-0.15, hi=-0.05, p=0.01, lrt_p=0.01)])
    texts = [a.get_text() for a in _figure(step.figure4, ideation, tmp_path)["ax"].texts]
    assert ".70*" in texts and ".80" in texts


def test_figure4_star_follows_the_likelihood_ratio_test(tmp_path):
    row = dict(group="all", n=300, events=40, auc_without=0.6, gain=0.1, lo=-0.01, hi=0.2)
    ideation = pd.DataFrame([dict(row, wave="week6", auc_with=0.7, p=0.09, lrt_p=0.001),
                             dict(row, wave="week18", auc_with=0.72, p=0.01, lrt_p=0.2)])
    texts = [a.get_text() for a in _figure(step.figure4, ideation, tmp_path)["ax"].texts]
    assert ".70*" in texts and ".72" in texts


def test_points_with_one_self_report_value(tmp_path, monkeypatch):
    _outputs(tmp_path)
    step06 = importlib.import_module("06_concurrent_validity")
    both = pd.DataFrame({"own": [0.0] * 20, "llm": np.linspace(0, 5, 20)})
    monkeypatch.setattr(step06, "pairs", lambda sample, tables: {q: both for q in QUESTIONNAIRES})
    monkeypatch.setattr(step, "read_inputs", lambda folder, names: {})
    pd.DataFrame({"person": ["p"]}).to_csv(tmp_path / "sample.csv", index=False)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path / "results"), "--points", "in"])
    step.main()
    assert (tmp_path / "figure2_points.png").stat().st_size > 0
