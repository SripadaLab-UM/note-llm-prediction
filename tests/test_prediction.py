# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 07 on small hand-made tables, and end to end on the synthetic folder."""

import importlib

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import config

step = importlib.import_module("07_prediction")
first = importlib.import_module("01_build_sample")


def test_covariate_sets_start_with_the_own_baseline_and_name_each_column_once():
    assert step.covariates("phq9", "own baseline") == ["phq9_total_baseline"]
    symptoms = step.covariates("phq9", "+ symptoms")
    assert symptoms[0] == "phq9_total_baseline" and len(symptoms) == len(set(symptoms)) == len(config.SYMPTOMS)
    pcl5 = step.covariates("pcl5", "+ demographics")
    assert pcl5[0] == "pcl5_total_baseline" and pcl5[-len(config.DEMOGRAPHICS):] == config.DEMOGRAPHICS
    assert len(pcl5) == 1 + len(config.SYMPTOMS) + len(config.TRAITS) + len(config.DEMOGRAPHICS)


def test_partial_r_equals_the_t_of_the_score_in_ols():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "score"])
    frame["outcome"] = frame["a"] + 0.4 * frame["score"] + rng.normal(size=80)
    result = step.fit(frame, ["a", "b"])
    model = sm.OLS(frame["outcome"], sm.add_constant(frame[["score", "a", "b"]])).fit()
    t = model.tvalues["score"]
    assert np.isclose(result["r"], np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + model.df_resid)))
    assert np.isclose(result["p"], model.pvalues["score"])
    assert result["delta_r2"] > 0 and np.isnan(step.fit(frame.head(5), ["a", "b"])["r"])


def test_runs_on_the_synthetic_folder(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    monkeypatch.setattr("sys.argv", ["07_prediction.py", str(synthetic_folder), str(tmp_path / "01"),
                                     str(tmp_path / "07")])
    step.main()
    table = pd.read_csv(tmp_path / "07" / "prediction.csv")
    assert set(table["wave"]) == set(config.OUTCOME_WAVES)
    n = table.groupby(["sample", "questionnaire", "wave"])["n"].nunique()
    assert (n == 1).all()                                                   # one set of rows for every step
    size = table.groupby("sample")["n"].max()
    assert size["baseline before the note"] <= size["analysis"]


def test_an_outcome_nobody_answered_gets_n_0(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str},
                         keep_default_na=False, na_values=[""])
    tables = step.read_inputs(synthetic_folder, ["participants", "llm_items", "llm_global"])
    table = step.build(sample.drop(columns="gad7_total_week18"), tables)
    assert (table.loc[(table["questionnaire"] == "gad7") & (table["wave"] == "week18"), "n"] == 0).all()
    table = step.build(sample.drop(columns="pcl5_total_baseline"), tables)         # a covariate nobody answered
    assert (table.loc[table["questionnaire"] == "pcl5", "n"] == 0).all()
    assert (table.loc[table["questionnaire"] == "phq9", "n"] > 0).all()


def test_the_subgroup_is_baseline_on_a_day_before_the_note(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str},
                         keep_default_na=False, na_values=[""])
    tables = step.read_inputs(synthetic_folder, ["participants", "llm_items", "llm_global"])
    analysis = sample[sample["analysis"]].copy()
    analysis["note_day"] = analysis["day_baseline"] + [(1, 0, -1)[i % 3] for i in range(len(analysis))]   # before, same day, after
    table = step.build(analysis, tables)
    cell = lambda name: table[(table["sample"] == name) & (table["questionnaire"] == "phq9")
                              & (table["wave"] == "week6") & (table["covariates"] == "own baseline")]["n"].item()
    # the same cell on hand-picked people: complete on the score, the outcome and every covariate of the last step
    people = analysis.merge(tables["participants"], on="person").set_index("person")
    codes = step.demographic_codes(people)
    scores = step.llm_scores(tables["llm_items"], tables["llm_global"])
    scores = scores[(scores["version"] == config.PRIMARY_VERSION) & (scores["questionnaire"] == "phq9")]
    score = scores.merge(people[["visit"]].reset_index(), on=["person", "visit"]).set_index("person")["item_sum"]
    columns = people.drop(columns=codes.columns, errors="ignore").join(codes)
    complete = columns[step.covariates("phq9", "+ demographics") + ["phq9_total_week6"]].notna().all(axis=1)
    complete &= score.reindex(people.index).notna()
    first_baseline = people["day_baseline"] < people["note_day"]
    assert cell("analysis") == int(complete.sum())
    assert cell("baseline before the note") == int((complete & first_baseline).sum())
    assert 0 < cell("baseline before the note") < cell("analysis")


def _large_sample(tmp_path, monkeypatch, people=300):
    import make_synthetic
    import schema
    folder = tmp_path / "data"
    folder.mkdir()
    for name, table in make_synthetic.make(people=people, seed=1).items():
        table[list(schema.TABLES[name]["columns"])].to_csv(folder / f"{name}.csv", index=False)
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(folder), str(tmp_path / "01")])
    first.main()
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str},
                         keep_default_na=False, na_values=[""])
    return sample, step.read_inputs(folder, ["participants", "llm_items", "llm_global"])


def test_horizon_bands_match_a_hand_built_partial_r(tmp_path, monkeypatch):
    sample, tables = _large_sample(tmp_path, monkeypatch)
    table = step.horizon(sample, tables)
    assert len(table) == len(step.schema.QUESTIONNAIRES) * 2 * len(config.HORIZON_BANDS)
    # PHQ-9, note line, 3-8 weeks, by hand: eligible people, both waves, a participant's earlier wave in the band
    people = sample[sample["eligible"]].merge(tables["participants"], on="person").set_index("person")
    codes = step.demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    scores = step.llm_scores(tables["llm_items"], tables["llm_global"])
    scores = scores[(scores["version"] == config.PRIMARY_VERSION) & (scores["questionnaire"] == "phq9")]
    score = scores.merge(people[["visit"]].reset_index(), on=["person", "visit"]).set_index("person")["item_sum"]
    last = step.covariates("phq9", "+ demographics")
    low, high = config.HORIZON_BANDS["3-8 weeks"]
    rows = []
    for k, wave in enumerate(config.OUTCOME_WAVES):
        days = people[f"day_{wave}"] - people["note_day"]
        rows.append(people.assign(score=score, outcome=people[f"phq9_total_{wave}"], wave=float(k), days=days,
                                  gap=(people["note_day"] - people["day_baseline"]) / 30, to_survey=days / 30))
    frame = pd.concat(rows)[["score", "outcome", "wave", "days", "gap", "to_survey", *last]].dropna()
    frame = frame[(frame["days"] >= low) & (frame["days"] <= high)].sort_values("wave", kind="stable")
    frame = frame[~frame.index.duplicated()]
    expected = step.stats.partial_r(frame["outcome"].to_numpy(), frame["score"].to_numpy(),
                                    frame[[*last, "wave", "gap", "to_survey"]].to_numpy())
    row = table[(table["questionnaire"] == "phq9") & (table["line"] == "note") & (table["band"] == "3-8 weeks")]
    assert row["n"].item() == expected["n"] > 0
    assert np.isclose(row["r"].item(), expected["r"]) and np.isclose(row["p"].item(), expected["p"])


def test_horizon_baseline_line_on_its_own_clock(tmp_path, monkeypatch):
    sample, tables = _large_sample(tmp_path, monkeypatch)
    table = step.horizon(sample, tables)
    # PHQ-9, baseline-survey line, 3-8 weeks from the baseline survey: own baseline as predictor, score a covariate
    people = sample[sample["eligible"]].merge(tables["participants"], on="person").set_index("person")
    codes = step.demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    scores = step.llm_scores(tables["llm_items"], tables["llm_global"])
    scores = scores[(scores["version"] == config.PRIMARY_VERSION) & (scores["questionnaire"] == "phq9")]
    score = scores.merge(people[["visit"]].reset_index(), on=["person", "visit"]).set_index("person")["item_sum"]
    last = step.covariates("phq9", "+ demographics")
    low, high = config.HORIZON_BANDS["3-8 weeks"]
    rows = []
    for k, wave in enumerate(config.OUTCOME_WAVES):
        rows.append(people.assign(score=score, outcome=people[f"phq9_total_{wave}"], wave=float(k),
                                  days=people[f"day_{wave}"] - people["day_baseline"],
                                  gap=(people["note_day"] - people["day_baseline"]) / 30,
                                  to_survey=(people[f"day_{wave}"] - people["note_day"]) / 30))
    frame = pd.concat(rows)[["score", "outcome", "wave", "days", "gap", "to_survey", *last]].dropna()
    frame = frame[(frame["days"] >= low) & (frame["days"] <= high)].sort_values("wave", kind="stable")
    frame = frame[~frame.index.duplicated()]
    expected = step.stats.partial_r(frame["outcome"].to_numpy(), frame[last[0]].to_numpy(),
                                    frame[[*last[1:], "score", "wave", "gap", "to_survey"]].to_numpy())
    row = table[(table["questionnaire"] == "phq9") & (table["line"] == "baseline survey")
                & (table["band"] == "3-8 weeks")]
    assert row["n"].item() == expected["n"] > 0
    assert np.isclose(row["r"].item(), expected["r"]) and np.isclose(row["p"].item(), expected["p"])


def test_horizon_keeps_the_earlier_wave_when_both_fall_in_one_band(tmp_path, monkeypatch):
    sample, tables = _large_sample(tmp_path, monkeypatch)
    sample["eligible"] &= sample["phq9_total_week6"].notna()
    sample["day_week6"] = sample["note_day"] + 60                    # both waves 8-16 weeks after the note
    sample["day_week18"] = sample["note_day"] + 100
    row = step.horizon(sample, tables).set_index(["questionnaire", "line", "band"]).loc[("phq9", "note", "8-16 weeks")]
    both = step.horizon(sample.assign(day_week18=sample["note_day"] + 200), tables)
    week6 = both.set_index(["questionnaire", "line", "band"]).loc[("phq9", "note", "8-16 weeks")]
    assert row["median_weeks"] == pytest.approx(60 / 7)              # week 6 kept, not week 18
    assert row["n"] == week6["n"] > 0                                 # one row per person
    assert row["r"] == pytest.approx(week6["r"])


def test_horizon_uses_every_eligible_note_not_only_the_30_day_window(tmp_path, monkeypatch):
    sample, tables = _large_sample(tmp_path, monkeypatch)
    assert (sample["eligible"] & ~sample["analysis"]).any()
    full = step.horizon(sample, tables)
    window = step.horizon(sample.assign(eligible=sample["analysis"]), tables)
    assert full["n"].sum() > window["n"].sum()
