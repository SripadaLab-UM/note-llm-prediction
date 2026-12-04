# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 09 and stats.interaction."""

import importlib

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

import config
import schema
import stats

step = importlib.import_module("09_ambient")
first = importlib.import_module("01_build_sample")


def test_interaction_matches_the_formula_fit():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(dict(x=rng.normal(size=120), g=rng.integers(0, 2, 120), c=rng.normal(size=120)))
    frame["y"] = frame["x"] + 0.5 * frame["x"] * frame["g"] + frame["c"] + rng.normal(size=120)
    fit = smf.ols("y ~ c + x * g", data=frame).fit()
    result = stats.interaction(frame["y"], frame["x"], frame["g"], frame[["c"]])
    assert result["coef"] == pytest.approx(fit.params["x:g"]) and result["p"] == pytest.approx(fit.pvalues["x:g"])
    assert [result["lo"], result["hi"]] == pytest.approx(list(fit.conf_int().loc["x:g"]))


def test_interaction_with_one_group_is_blank():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=50), rng.normal(size=50)
    assert np.isnan(stats.interaction(y, x, np.ones(50))["coef"])
    assert np.isnan(stats.interaction(y[:3], x[:3], np.array([0.0, 1.0, 1.0]))["coef"])


def test_runs_on_the_synthetic_folder(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    monkeypatch.setattr("sys.argv", ["09_ambient.py", str(synthetic_folder), str(tmp_path / "01"),
                                     str(tmp_path / "09")])
    step.main()
    by_type = pd.read_csv(tmp_path / "09" / "ambient.csv")
    interactions = pd.read_csv(tmp_path / "09" / "ambient_interaction.csv")
    waves = ["baseline", *config.OUTCOME_WAVES]
    assert len(by_type) == len(schema.QUESTIONNAIRES) * len(waves) * len(step.NOTE_TYPES)
    assert len(interactions) == len(schema.QUESTIONNAIRES) * len(config.OUTCOME_WAVES)
    later = by_type[by_type["wave"] != "baseline"].groupby(["questionnaire", "wave"])["n"].sum()
    assert (later == interactions.set_index(["questionnaire", "wave"])["n"].reindex(later.index)).all()


def test_rows_by_note_type_are_the_partial_r_in_each(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str},
                         keep_default_na=False, na_values=[""])
    tables = step.read_inputs(synthetic_folder, ["participants", "llm_items", "llm_global"])
    sample = sample.assign(ambient=[float(i % 2) for i in range(len(sample))])
    by_type, _ = step.build(sample, tables)
    people = sample[sample["analysis"]].merge(tables["participants"], on="person").set_index("person")
    people = people.drop(columns=step.demographic_codes(people).columns, errors="ignore").join(
        step.demographic_codes(people))
    scores = step.llm_scores(tables["llm_items"], tables["llm_global"])
    scores = scores[(scores["version"] == config.PRIMARY_VERSION) & (scores["questionnaire"] == "phq9")]
    score = scores.merge(people[["visit"]].reset_index(), on=["person", "visit"]).set_index("person")["item_sum"]
    frame = people.assign(score=score.reindex(people.index))
    columns = ["score", "phq9_total_baseline", "ambient", *config.DEMOGRAPHICS]
    rows = frame[columns].astype(float).dropna()
    rows = rows[rows["ambient"] == 1.0]
    expected = stats.partial_r(rows["phq9_total_baseline"].to_numpy(), rows["score"].to_numpy(),
                               rows[config.DEMOGRAPHICS].to_numpy())
    row = by_type[(by_type["questionnaire"] == "phq9") & (by_type["wave"] == "baseline")
                  & (by_type["note_type"] == "ambient AI")].iloc[0]
    assert row["n"] == expected["n"] > 0
    assert np.isclose(row["r"], expected["r"], equal_nan=True)
