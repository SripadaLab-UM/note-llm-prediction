# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 06 and the shared score helpers on small hand-made tables, and end to end on the synthetic folder."""

import importlib

import numpy as np
import pandas as pd

import config
import schema
import scores

step = importlib.import_module("06_concurrent_validity")
first = importlib.import_module("01_build_sample")


def _items(person="A", values=None, models=None, questionnaire="gad7"):
    rows = []
    for model in models or config.RATER_MODELS:
        for item in schema.ITEMS[questionnaire]:
            value = (values or {}).get((model, item), 1.0)
            rows.append(dict(person=person, visit="1", version="raw", model=model, questionnaire=questionnaire,
                             item=item, value=value))
    return pd.DataFrame(rows)


def _ratings(rows):
    return pd.DataFrame(rows, columns=["person", "visit", "version", "model", "questionnaire", "value"])


def test_a_model_with_an_unanswered_item_has_no_sum():
    sums = scores.item_sums(_items(values={(config.RATER_MODELS[0], 3): np.nan}))
    by_model = sums.set_index("model")["score"]
    assert np.isnan(by_model[config.RATER_MODELS[0]]) and by_model[config.RATER_MODELS[1]] == 7.0


def test_the_five_model_score_needs_every_model():
    table = scores.llm_scores(_items(), _ratings([]))
    assert table["item_sum"].tolist() == [7.0]
    table = scores.llm_scores(_items(models=config.RATER_MODELS[1:]), _ratings([]))
    assert table["item_sum"].isna().all()


def test_one_row_per_rated_visit():
    items = pd.concat([_items("A"), _items("B").assign(visit="2"), _items("C").assign(visit="3")])
    assert len(scores.llm_scores(items, _ratings([]))) == 3


def test_global_rating_comes_from_the_global_model_only():
    ratings = _ratings([("A", "1", "raw", config.GLOBAL_MODEL, "gad7", 12.0),
                        ("A", "1", "raw", config.RATER_MODELS[0], "gad7", 3.0)])
    table = scores.llm_scores(_items(), ratings)
    assert table[["item_sum", "global"]].values.tolist() == [[7.0, 12.0]]


def test_demographic_codes():
    people = pd.DataFrame({
        "age": [30, None, 40, 50],
        "gender": ["Female", "Male", "Non-binary", "Prefer not to answer"],
        "race": ["White", "Black or African American", "White; Asian", None],
        "hispanic": ["yes", "no", None, "no"],
        "education": ["Bachelor's degree", "Master's degree", "Some college", "Prefer not to answer"],
        "department_type": ["RUB clinics", "UHS", "Other", None]})
    codes = scores.demographic_codes(people)
    assert list(codes) == config.DEMOGRAPHICS
    pd.testing.assert_series_equal(codes["female"], pd.Series([1.0, 0.0, 0.0, np.nan]), check_names=False)
    pd.testing.assert_series_equal(codes["gender_other"], pd.Series([0.0, 0.0, 1.0, np.nan]), check_names=False)
    assert codes["race_black"].tolist()[:3] == [0.0, 1.0, 0.0] and codes["race_other"].tolist()[:3] == [0, 0, 1]
    assert np.isnan(codes.loc[3, "race_other"]) and np.isnan(codes.loc[2, "hispanic"])
    assert codes.loc[0, list(scores.EDUCATION)].sum() == 0                      # bachelor's: the reference
    assert codes.loc[1, "edu_master"] == 1 and codes.loc[3, list(scores.EDUCATION)].isna().all()
    assert codes["dept_uhs"].tolist()[:3] == [0, 1, 0] and codes["dept_other"].tolist()[:3] == [0, 0, 1]
    assert np.isnan(codes.loc[3, "dept_uhs"])


def test_correlation_matches_numpy_and_needs_enough_rows():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=40))
    y = pd.Series(x + rng.normal(size=40))
    y[0] = np.nan
    result = step.correlation(x, y)
    assert result["n"] == 39
    assert np.isclose(result["r"], np.corrcoef(x[1:], y[1:])[0, 1])
    assert not np.isnan(step.correlation(x[:5], y[:5])["r"])            # 4 pairs
    assert np.isnan(step.correlation(x[:4], y[:4])["r"])                # 3 pairs
    constant = pd.DataFrame({"a": 1.0, "b": 0.0}, index=x.index)          # covariates that never vary
    assert np.isclose(step.correlation(x, y, constant)["r"], result["r"])


def test_a_questionnaire_without_baseline_scores_gets_n_0(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str})
    sample = sample.drop(columns=[c for c in sample if c.startswith("pcl5_")])
    tables = step.read_inputs(synthetic_folder, ["participants", "llm_items", "llm_global"])
    table = step.build(sample, tables)
    assert (table.loc[table["questionnaire"] == "pcl5", "n"] == 0).all()
    assert (table.loc[table["questionnaire"] == "phq9", "n"] > 0).all()


def test_runs_on_the_synthetic_folder(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    monkeypatch.setattr("sys.argv", ["06_concurrent_validity.py", str(synthetic_folder), str(tmp_path / "01"),
                                     str(tmp_path / "06")])
    step.main()
    table = pd.read_csv(tmp_path / "06" / "concurrent.csv")
    assert set(table.loc[table["score"] == "global rating", "version"]) <= {config.PRIMARY_VERSION}
    assert (table["n_adjusted"] <= table["n"]).all()
    analysis = pd.read_csv(tmp_path / "01" / "sample.csv")["analysis"].sum()
    assert (table["n"] <= analysis).all()
