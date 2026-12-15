# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 05 on small hand-made tables, and end to end on the synthetic folder."""

import importlib

import numpy as np
import pandas as pd
import pytest

from inputs import read_inputs

step = importlib.import_module("05_table1")
first = importlib.import_module("01_build_sample")
prediction = importlib.import_module("07_prediction")


def test_categories_with_exact_counts_and_missing_last():
    values = pd.Series(["B"] * 3 + ["A"] * 20 + ["C"] * 3 + [None] * 2)
    rows = [(r["category"], r["n"], r["pct"]) for r in step.categorical("x", values, 28)]
    assert rows == [("A", 20, pytest.approx(100 * 20 / 28)), ("B", 3, pytest.approx(100 * 3 / 28)),
                    ("C", 3, pytest.approx(100 * 3 / 28)), ("Missing", 2, pytest.approx(100 * 2 / 28))]


def test_percent_and_mean_stay_unrounded():
    row = step.categorical("x", pd.Series(["A"] * 546 + ["B"] * 240), 786)[0]
    assert row["pct"] == pytest.approx(69.4656, abs=1e-4)                     # step 10 rounds once: 69, not 70
    assert step.continuous("x", pd.Series([1.0, 1.0, 1.0, 2.0]), 4)["sd"] == pytest.approx(0.5)
    assert step.continuous("x", pd.Series([0.0, 0.0, 1.0]), 3)["mean"] == pytest.approx(1 / 3)


def test_yes_no_rows_keep_their_order():
    rows = step.categorical("x", step.yes_no(pd.Series([0, 0, 1, None])), 4, step.YES_NO)
    assert [(r["category"], r["n"]) for r in rows] == [("Yes", 1), ("No", 2), ("Missing", 1)]
    rows = step.categorical("x", step.yes_no(pd.Series([True, True])), 2, step.YES_NO)
    assert [(r["category"], r["n"]) for r in rows] == [("Yes", 2), ("No", 0)]


def test_an_answer_spelled_missing_stops():
    with pytest.raises(ValueError, match="Missing"):
        step.categorical("x", pd.Series(["Missing", None]), 2)


def test_continuous():
    row = step.continuous("x", pd.Series([1.0, 2.0, 3.0, 4.0, None]), 5)
    assert (row["n"], row["pct"], row["mean"], row["median"], row["q1"], row["q3"]) == (4, 80.0, 2.5, 2.5, 1.75, 3.25)


def test_empty_sample_and_absent_measure():
    assert np.isnan(step.continuous("x", pd.Series([], dtype=float), 0)["pct"])
    people = pd.DataFrame({"a": [1.0]})
    assert step.column(people, "b").isna().all()


def _people(**columns):
    base = dict(person=["A", "B", "C"], visit=["1", "2", "3"], analysis=True, eligible=True,
                ambient=[1.0, 0.0, np.nan],
                words=[60.0, 70.0, 80.0], note_day=[10.0, 10.0, 10.0], day_baseline=[4.0, 30.0, 10.0],
                day_week6=[50.0, 40.0, np.nan], day_week18=[130.0, 30.0, 120.0], day_month12=np.nan,
                pansi_neg_total_baseline=[8.0, 9.0, np.nan], phq9_total_baseline=[5.0, 10.0, 15.0])
    base.update(columns)
    return pd.DataFrame(base)


def _participants(people=("A", "B", "C")):
    return pd.DataFrame({"person": list(people), "age": 30.0, "gender": "Female", "race": "White",
                         "hispanic": "no", "education": "Doctorate", "department_type": "UHS"})


def _scores():
    return pd.DataFrame({"person": ["A", "B", "C"], "visit": ["1", "2", "3"], "llm_phq9": [4.0, 6.0, np.nan]})


def test_rows_and_timing():
    table, times = step.build(_people(), _participants(), _scores())
    rows = table[table["sample"] == "analysis"].set_index(["characteristic", "category"])["n"]
    assert rows[("Any suicidal ideation at baseline", "Yes")] == 1          # 9 is above 8
    assert rows[("Any suicidal ideation at baseline", "No")] == 1           # 8 is not
    assert rows[("Any suicidal ideation at baseline", "Missing")] == 1
    assert rows[("Completed week 6 survey after the note", "Yes")] == 2
    assert not table["characteristic"].str.contains("month 12").any()       # month 12 is not reported
    assert rows[("Note written with ambient AI scribe", "Missing")] == 1
    assert ("Baseline PCL-5", "") in rows.index                              # absent measure: a row with n 0
    timing = times[times["sample"] == "analysis"].set_index("interval")
    assert (timing.loc["baseline to note", ["median", "q1", "q3"]] == [0.0, -10.0, 3.0]).all()
    assert timing.loc["note to week 6", "median"] == 35.0
    assert "note to month 12" not in timing.index
    assert timing.loc["baseline before the note", "n"] == 1                   # C, on the note's day, does not count
    assert timing.loc["baseline, note, week 6, week 18 in order", "n"] == 1


def test_person_missing_from_participants_stops():
    with pytest.raises(ValueError, match="not in participants.csv"):
        step.build(_people(), _participants(("A", "B")), _scores())


def test_runs_on_the_synthetic_folder(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    monkeypatch.setattr("sys.argv", ["05_table1.py", str(synthetic_folder), str(tmp_path / "01"), str(tmp_path / "05")])
    step.main()
    table = pd.read_csv(tmp_path / "05" / "table1.csv")
    flow = pd.read_csv(tmp_path / "01" / "flow.csv")["n"].tolist()
    people = table[table["characteristic"] == "Participants"].set_index("sample")["n"]
    assert (people["all index notes"], people["analysis"]) == (flow[3], flow[4])
    counts = table[table["category"].notna()].groupby(["sample", "characteristic"])["n"].sum()
    assert (counts == counts.index.get_level_values("sample").map(people)).all()   # categories add up to the sample
    # the prediction samples are exactly the people in step 07's main PHQ-9 model
    tables = read_inputs(synthetic_folder, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    models = prediction.build(sample, tables)
    main_model = models[(models["sample"] == "analysis") & (models["questionnaire"] == "phq9")
                        & (models["covariates"] == "+ demographics")].set_index("wave")["n"]
    assert people["week 6 prediction sample"] == main_model["week6"]
    assert people["week 18 prediction sample"] == main_model["week18"]
    completed = table[table["characteristic"] == "Completed week 6 survey after the note"].set_index(
        ["sample", "category"])["n"]
    assert completed.get(("week 6 prediction sample", "Yes"), 0) == people["week 6 prediction sample"]
