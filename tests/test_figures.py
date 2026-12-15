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
    adjusted = dict(n=90, r=0.2, lo=0.05, hi=0.35, p=0.02)                  # differs from the raw r on purpose
    pd.DataFrame([dict(sample=s, questionnaire=q, wave=w, covariates=c,
                       **{**est, **({"r": 0.25} if s == "baseline before the note" else {})})
                  for s in ("analysis", "baseline before the note") for q in QUESTIONNAIRES for w in step.WAVES
                  for c in ("own baseline", "+ demographics")]).to_csv(folder / "prediction.csv", index=False)
    pd.DataFrame([dict(version=v, questionnaire=q, score="item sum", **est,
                       **{f"{k}_adjusted": val for k, val in adjusted.items()})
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
                       hi=0.09, p=0.02) for g in ("all", "no ideation at baseline") for w in step.WAVES]).to_csv(
        folder / "ideation.csv", index=False)
    pd.DataFrame([dict(sample="analysis", characteristic="Participants", category="", n=100),
                  dict(sample="analysis", characteristic="Age, y", category="", n=100, mean=35.15, sd=14.85),
                  dict(sample="analysis", characteristic="Baseline PHQ-9", category="", n=100, mean=9.1, sd=5.0),
                  dict(sample="analysis", characteristic="Department type", category="BHCC", n=40, pct=40.0),
                  dict(sample="analysis", characteristic="Department type", category="RUB clinics", n=60, pct=60.0),
                  dict(sample="analysis", characteristic="Department type", category="UHS", n=5, pct=2.5),
                  dict(sample="analysis", characteristic="Note length, words", category="", n=100, mean=1620.5,
                       sd=1077.5),
                  *[dict(sample="analysis", characteristic="Note written with ambient AI scribe", category=c, n=n,
                         pct=n) for c, n in (("No", 90), ("Missing", 10), ("Yes", 0))],
                  *[dict(sample="analysis", characteristic="Race", category=c, n=n, pct=n)
                    for c, n in (("White", 50), ("Something else", 5), ("Asian", 20), ("Multiple Races", 10),
                                 ("Prefer not to answer", 2), ("American Indian/Alaska Native", 1))],
                  dict(sample="week 6 prediction sample", characteristic="Participants", category="", n=80),
                  *[dict(sample=s, characteristic="Baseline PCL-5", category="", n=n, mean=30.0, sd=18.0)
                    for s, n in (("analysis", 60), ("week 6 prediction sample", 45))],
                  *[dict(sample=s, characteristic="Completed week 6 survey after the note", category=c, n=n, pct=p)
                    for s, c, n, p in (("analysis", "Yes", 80, 80.0), ("analysis", "No", 20, 20.0),
                                       ("week 6 prediction sample", "Yes", 80, 100.0))],
                  dict(sample="all index notes", characteristic="Participants", category="", n=150)]).to_csv(
        folder / "table1.csv", index=False)


def test_each_figure_and_its_data(tmp_path, monkeypatch):
    _outputs(tmp_path)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path / "results")])
    step.main()
    results = tmp_path / "results"
    for name in ("figure3", "figure3a", "figure3b", "figure1", "figure2", "figure4", "table1", "table2"):
        assert (results / f"{name}.png").stat().st_size > 0 and (results / f"{name}.pdf").stat().st_size > 0
    assert not (results / "efigure1.png").exists()                  # step 09 outputs absent: skipped
    figure3a = pd.read_csv(results / "figure3a_data.csv")
    assert set(figure3a["covariates"]) == {"+ demographics"} and len(figure3a) == 2 * 4 * 2
    figure3b = pd.read_csv(results / "figure3b_data.csv")             # baseline bands under 100 people: not drawn
    assert set(figure3b["line"]) == {"note"} and len(figure3b) == 4 * len(config.HORIZON_BANDS)
    figure1 = pd.read_csv(results / "figure1_data.csv")
    assert len(figure1) == 40 and set(figure1["agreement_partial_r"]) == {0.2} and set(figure1["agreement_n"]) == {100}
    assert list(pd.read_csv(results / "figure2_data.csv").columns) == [
        "version", "questionnaire", "n_adjusted", "r_adjusted", "lo_adjusted", "hi_adjusted"]
    assert len(pd.read_csv(results / "figure4_data.csv")) == 4
    table1 = pd.read_csv(results / "table1_data.csv", keep_default_na=False)
    # "all index notes" is in table1.csv only, not in the drawn table
    assert list(table1.columns[1:]) == ["Analysis sample (n=100)", "Week 6 prediction sample (n=80)"]
    rows = table1.set_index(table1.columns[0])
    labels = list(rows.index)
    assert labels.index("Outpatient psychiatry") < labels.index("BHCC (primary care)")   # fixed order, any case
    assert rows.loc["BHCC (primary care)"].tolist() == ["40 (40)", "0 (0)"]
    ambient = labels.index("Ambient AI scribe, n (%)")
    assert labels[ambient + 1:ambient + 4] == ["Yes", "No", "Missing"]
    assert table1.iloc[ambient + 3, 1] == "10 (10)" and table1.iloc[ambient + 1, 1] == "0 (0)"
    pcl5 = labels.index("PTSD (PCL-5)")
    assert table1.iloc[pcl5 + 1].tolist() == ["With a PCL-5 score, n", "60", "45"]
    later = labels.index("Later survey completed, n (%)")
    assert labels[later + 1:later + 4] == ["Week 6", "Yes", "No"]
    assert table1.iloc[later + 2, 1:].tolist() == ["80 (80)", "\u2013"]     # the analysis sample only
    assert rows.loc["Depression (PHQ-9)"].tolist() == ["9.1 (5.0)", "\u2013"]
    assert rows.loc["UHS (student health)"].tolist()[0] == "5 (3)"                # rounded half up, once
    assert rows.loc["Age, y, mean (SD)"].tolist()[0] == "35.2 (14.9)"
    assert rows.loc["Length, words, mean (SD)"].tolist()[0] == "1,621 (1,078)"
    race = labels.index("Race, n (%)")                       # JAMA: alphabetical, catch-all answers last
    assert labels[race + 1:race + 7] == ["American Indian or Alaska Native", "Asian", "Multiple races", "White",
                                         "Something else", "Prefer not to answer"]
    table2 = pd.read_csv(results / "table2_data.csv")
    assert table2.iloc[0].tolist()[:1] + table2.iloc[0].tolist()[2:] == [
        "Depression (PHQ-9)", ".30 (.10 to .50)", 90, ".20 (.05 to .35)"]
    tables = (results / "tables.md").read_text()
    assert "PHQ-9) | 100 | 0.30 [0.10, 0.50] | 90 | 0.20 [0.05, 0.35]" in tables
    assert "| Participants | 100 |" in tables and "| Age, y, mean (SD) | 35.2 (14.9) |" in tables
    assert "| Baseline PHQ-9, mean (SD) | 9.1 (5.0) |" in tables
    assert config.PRIMARY_VERSION in step.VERSIONS


def test_step05_table_survives_when_results_is_the_outputs_folder(tmp_path, monkeypatch):
    _outputs(tmp_path)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path)])
    step.main()
    step.main()
    assert "sample" in pd.read_csv(tmp_path / "table1.csv").columns


def test_figure1a_draws_each_sample_in_its_color_and_row(tmp_path):
    prediction = pd.DataFrame([dict(sample=s, questionnaire=q, wave=w, covariates="+ demographics", n=100,
                                    r=0.3 if s == "analysis" else 0.25, lo=0.1, hi=0.5, p=0.01)
                               for s in step.SAMPLES for q in QUESTIONNAIRES for w in step.WAVES])
    ax = _figure(step.figure3a, prediction, tmp_path)["fig"].axes[0]
    top = len(QUESTIONNAIRES) - 1
    points = {(round(l.get_ydata()[0], 2), l.get_color()): l.get_xdata()[0] for l in ax.lines if l.get_marker() == "o"}
    assert points[(top + step.SUB[0], step.style.GROUPS[0])] == 0.3
    assert points[(top + step.SUB[1], step.style.GROUPS[1])] == 0.25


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
    scores = []
    monkeypatch.setattr(step06, "pairs",
                        lambda sample, tables, score: scores.append(score) or {q: both for q in QUESTIONNAIRES})
    monkeypatch.setattr(step, "read_inputs", lambda folder, names: {})
    pd.DataFrame({"person": ["p"]}).to_csv(tmp_path / "sample.csv", index=False)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path / "results"), "--points", "in"])
    step.main()
    assert scores == ["item_sum", "global"]
    for name in ("figure1_points", "supplement_global_points"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert not (tmp_path / "results" / f"{name}.png").exists()


def test_line_matches_polyfit():
    import stats
    rng = np.random.default_rng(1)
    x = rng.integers(0, 27, 300).astype(float)
    y = 3 + 0.5 * x + rng.normal(0, 3, 300)
    slope, intercept = np.polyfit(x, y, 1)
    fit = stats.line(x, y)
    assert fit["slope"] == pytest.approx(slope) and fit["intercept"] == pytest.approx(intercept)
    assert fit["residual_sd"] == pytest.approx(np.std(y - intercept - slope * x, ddof=2))


def test_points_refused_when_results_is_the_outputs_folder(tmp_path, monkeypatch):
    _outputs(tmp_path)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path), "--points", "in"])
    with pytest.raises(SystemExit):
        step.main()
    assert not (tmp_path / "figure1_points.png").exists()


def test_figure4_axis_holds_every_auc(tmp_path):
    ideation = pd.DataFrame([dict(group="all", wave="week6", n=300, events=40, auc_without=0.34, auc_with=0.97,
                                  gain=0.63, lo=0.5, hi=0.7, p=0.01)])
    step.style.apply()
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
    step.style.apply()
    captured = {}
    original = step.save
    step.save = lambda fig, data, results, name: captured.update(ax=fig.axes[0], fig=fig)
    try:
        draw(*args)
    finally:
        step.save = original
    return captured


def _concurrent(r=0.5, lo=0.4, hi=0.6, versions=None):
    est = dict(n=100, r=r, lo=lo, hi=hi, p=0.01)
    return pd.DataFrame([dict(version=v, questionnaire=q, score="item sum", **est,
                              **{f"{k}_adjusted": val for k, val in est.items()})
                         for v in (versions or step.VERSIONS) for q in QUESTIONNAIRES])


def test_figure3_without_the_raw_version(tmp_path):
    concurrent = _concurrent(versions=[config.PRIMARY_VERSION])
    assert _figure(step.figure2, concurrent, tmp_path)["ax"] is not None


def test_figure3_y_axis_from_zero_to_point_eight(tmp_path):
    assert _figure(step.figure2, _concurrent(lo=0.4), tmp_path)["ax"].get_ylim() == pytest.approx((0, 0.8))
    assert _figure(step.figure2, _concurrent(lo=-0.1), tmp_path)["ax"].get_ylim()[0] < -0.1


def test_figure3_primary_label_and_partial_r(tmp_path):
    concurrent = _concurrent()
    concurrent[["r_adjusted", "lo_adjusted", "hi_adjusted"]] = [0.2, 0.1, 0.3]   # the figure plots the partial r
    drawn = _figure(step.figure2, concurrent, tmp_path)
    assert "Primary" in [text.get_text() for text in drawn["ax"].texts]
    ys = np.concatenate([np.asarray(line.get_ydata(), float) for line in drawn["ax"].lines
                         if len(line.get_ydata()) == len(step.VERSIONS)])
    assert len(ys) and np.allclose(ys, 0.2)
    labels = [text.get_text() for text in drawn["fig"].texts]
    assert any("demographics" in text for text in labels)
    bars = [c for c in drawn["ax"].containers if hasattr(c, "lines") and len(c.lines[2])]
    ends = np.concatenate([np.asarray(c.lines[2][0].get_segments())[:, :, 1] for c in bars])
    assert np.allclose(ends.min(axis=1), 0.1) and np.allclose(ends.max(axis=1), 0.3)
    keys = [l for l in drawn["ax"].lines if not l.get_clip_on()]
    assert sorted(l.get_color() for l in keys) == sorted(step.style.GROUPS[:4])


def test_number_format_has_no_leading_zero_and_a_true_minus():
    assert step.style.r(-0.1) == "\u2212.10" and step.style.r(0.42) == ".42" and step.style.r(1.0) == "1.00"
    assert step.style.p(0.0004) == "<.001" and step.style.p_text(0.024) == "p = .024"
    assert step.style.r(np.nan) == "\u2013" and step.style.r(-0.004) == ".00" and step.style.r(-0.04, 1) == ".0"


def test_figure4_star_on_a_negative_gain(tmp_path):
    ideation = pd.DataFrame([dict(group="all", wave="week6", n=300, events=40, auc_without=0.8, auc_with=0.7,
                                  gain=-0.1, lo=-0.15, hi=-0.05, p=0.01)])
    texts = [a.get_text() for a in _figure(step.figure4, ideation, tmp_path)["ax"].texts]
    assert "\u2212.10*\n(\u2212.15 to \u2212.05)" in texts


def test_figure4_star_follows_the_bootstrap_p(tmp_path):
    row = dict(group="all", n=300, events=40, auc_without=0.6, lo=-0.01, hi=0.2)
    ideation = pd.DataFrame([dict(row, wave="week6", auc_with=0.7, gain=0.1, p=0.09),
                             dict(row, wave="week18", auc_with=0.72, gain=0.12, p=0.01)])
    texts = [a.get_text().split("\n")[0] for a in _figure(step.figure4, ideation, tmp_path)["ax"].texts]
    assert "+.10" in texts and "+.12*" in texts


def test_points_with_one_self_report_value(tmp_path, monkeypatch):
    _outputs(tmp_path)
    step06 = importlib.import_module("06_concurrent_validity")
    both = pd.DataFrame({"own": [0.0] * 20, "llm": np.linspace(0, 5, 20)})
    scores = []
    monkeypatch.setattr(step06, "pairs",
                        lambda sample, tables, score: scores.append(score) or {q: both for q in QUESTIONNAIRES})
    monkeypatch.setattr(step, "read_inputs", lambda folder, names: {})
    pd.DataFrame({"person": ["p"]}).to_csv(tmp_path / "sample.csv", index=False)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path / "results"), "--points", "in"])
    step.main()
    assert (tmp_path / "figure1_points.png").stat().st_size > 0


def _horizon(hidden):
    return pd.DataFrame([dict(questionnaire=q, line="note", band=band, median_weeks=(low + 10) / 7,
                              n=30 if (q, band) in hidden else 80, r=0.2, lo=0.05, hi=0.35, p=0.01)
                         for q in QUESTIONNAIRES for band, (low, _) in config.HORIZON_BANDS.items()])


def test_figure1b_breaks_the_line_at_a_hidden_band_and_bars_a_lone_point(tmp_path):
    bands = list(config.HORIZON_BANDS)
    hidden = {("phq9", bands[1]), ("gad7", bands[0]), ("gad7", bands[2]), ("gad7", bands[3])}
    axes = _figure(step.figure3b, _horizon(hidden), tmp_path)["fig"].axes
    line = [l for l in axes[0].lines if len(l.get_ydata()) == len(bands)][0]
    assert np.isnan(np.asarray(line.get_ydata(), float)[1])           # PHQ-9: no line across the hidden band
    bars = [c for c in axes[1].containers if hasattr(c, "lines") and len(c.lines[2])]
    assert any(len(c.lines[2][0].get_segments()) == 1 for c in bars)  # GAD-7: one band shown, with its interval
    open_band = _horizon(set())["median_weeks"].iloc[-1]
    assert axes[0].get_xticks()[-1] == pytest.approx(open_band)       # the open band's label at its median


def test_figure1b_axis_holds_a_low_interval(tmp_path):
    horizon = _horizon(set())
    horizon.loc[0, ["r", "lo"]] = [-0.2, -0.42]
    ax = _figure(step.figure3b, horizon, tmp_path)["ax"]
    assert ax.get_ylim()[0] < -0.42 and all(t <= ax.get_ylim()[1] for t in ax.get_yticks())


def _difference(lo=-0.12, hi=0.14):
    return pd.DataFrame([dict(questionnaire=q, result=result, note_type=t, n=100, r=0.3, lo=lo, hi=hi, p=0.2)
                         for q in QUESTIONNAIRES for result in ("agreement", *step.WAVES)
                         for t in ("ambient AI", "traditional", "difference")])


def test_efigure1_ticks_are_distinct_and_p_beside_each_row(tmp_path):
    fig = _figure(step.efigure1, _difference(), tmp_path)["fig"]
    for ax in fig.axes[:3]:
        fig.canvas.draw()
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert len(labels) == len(set(labels)) > 1
        assert [t.get_text() for t in ax.texts].count(".200") == len(QUESTIONNAIRES)


def test_efigure1_axis_holds_every_interval(tmp_path):
    ax = _figure(step.efigure1, _difference(lo=-0.55, hi=0.97), tmp_path)["ax"]
    assert ax.get_xlim()[0] <= -0.55 and ax.get_xlim()[1] >= 0.97


def test_figure4_row_names_what_the_model_controls_for(tmp_path):
    ideation = pd.DataFrame([dict(group=g, wave="week6", n=300, events=40, auc_without=0.6, auc_with=0.7, gain=0.1,
                                  lo=0.0, hi=0.2, p=0.01) for g in ("all", "no ideation at baseline")])
    labels = [t.get_text() for t in _figure(step.figure4, ideation, tmp_path)["ax"].get_yticklabels()]
    assert labels == ["All participants, week 6\ncontrolling for baseline\nPANSI\u2212 and demographics\n"
                      "40 of 300 with ideation",
                      "No ideation at baseline, week 6\ncontrolling for demographics\n40 of 300 with ideation"]


def test_table2_with_a_missing_n(tmp_path):
    concurrent = _concurrent()
    concurrent["n_adjusted"] = np.nan
    step.style.apply()
    step.table2(concurrent, tmp_path)
    assert (tmp_path / "table2_data.csv").exists()


def test_table_refuses_a_header_wider_than_its_column(tmp_path):
    step.style.apply()
    with pytest.raises(ValueError, match="wider than its column"):
        step.style.table([["a", "1", "2"]], ["", "Condition-focused clinic", "Initial consultation (UHS)"],
                         tmp_path / "t", widths=[0.8, 0.1, 0.1])
    step.style.table([["a", "1", "2"]], ["", "Condition-\nfocused", "Initial"], tmp_path / "t",
                     widths=[0.5, 0.25, 0.25])


def test_fixed_rounds_half_up_once():
    assert [step.style.fixed(v) for v in (69.47, 2.5, 0.5, 1620.5)] == ["69", "3", "1", "1,621"]
    assert [step.style.fixed(v, 1) for v in (5.75, 35.15, 14.85, 10.6)] == ["5.8", "35.2", "14.9", "10.6"]
    assert [step.style.fixed(v) for v in (float("nan"), None, float("inf"))] == ["\u2013"] * 3
