# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 01 on small hand-made tables, and end to end on the synthetic folder."""

import importlib

import pandas as pd

import config

step = importlib.import_module("01_build_sample")


def _notes(rows):
    """Notes table from (person, visit, note_order, day, status, text, ambient) rows."""
    frame = pd.DataFrame(rows, columns=["person", "visit", "note_order", "day", "status", "text", "ambient"])
    return frame.assign(visit_type="NEW", department="CLINIC", department_type="RUB clinics",
                        day=frame["day"].astype("Int64"), ambient=frame["ambient"].astype("Int64"))


def _tables(notes, surveys=(), index_day=None):
    people = sorted(set(notes["person"]))
    participants = pd.DataFrame({"person": people,
                                 "index_day": pd.array(index_day or [0] * len(people), dtype="Int64")})
    surveys = pd.DataFrame(list(surveys), columns=["person", "wave", "measure", "day", "value"])
    surveys["day"] = surveys["day"].astype("Int64")
    return {"participants": participants, "notes": notes, "surveys": surveys}


def test_index_visit_is_the_completed_visit_on_the_index_day():
    notes = _notes([
        ("A", "99", 1, 0, "Completed", "first visit", 0),        # smaller as a number, larger as text
        ("A", "100", 1, 0, "Completed", "second visit", 0),
        ("A", "98", 1, 0, "Canceled", "canceled visit", 0),
        ("A", "97", 1, -5, "Completed", "earlier visit", 0),
        ("B", "200", 1, 3, "Completed", "not on the index day", 0),
        ("C", "300", 1, 0, " Completed ", "spaces around the status", 0),
        ("D", "400", 1, 0, "Completed", "no index day", 0),
        ("E", "7", 1, 0, "Completed", "same number, larger code", 0),
        ("E", "07", 1, 0, "Completed", "same number, smaller code", 0),
    ])
    sample, index_notes, _ = step.build(_tables(notes, index_day=[0, 0, 0, None, 0]))
    assert index_notes.set_index("person")["text"].to_dict() == {
        "A": "first visit", "C": "spaces around the status", "E": "same number, smaller code"}
    assert sample.set_index("person")["visit"].isna().to_dict() == dict(A=False, B=True, C=False, D=True, E=False)


def test_notes_of_a_visit_are_joined_in_order():
    notes = _notes([
        ("A", "1", 2, 0, "completed", "two words", 1),
        ("A", "1", 1, 0, "Completed", "one", 0),
    ])
    sample, index_notes, _ = step.build(_tables(notes))
    assert index_notes["text"].iloc[0] == "one" + step.SEPARATOR + "two words"
    row = sample.iloc[0]
    assert (row["notes"], row["words"], row["ambient"]) == (2, 3, 1)


def test_visit_details_come_from_the_first_note():
    notes = _notes([("A", "1", 1, 0, "Completed", "one", 0), ("A", "1", 2, 0, "Completed", "two", 0)])
    notes.loc[0, ["visit_type", "department", "department_type"]] = None
    row = step.build(_tables(notes))[0].iloc[0]
    assert row[["visit_type", "department", "department_type"]].isna().all()


def test_later_waves_count_from_the_note_day():
    notes = _notes([("A", "1", 1, 10, "Completed", "note", 0)])
    surveys = [("A", "baseline", "phq9_total", 40, 5.0),          # baseline kept whatever its day
               ("A", "week6", "phq9_total", 10, 6.0),             # same day as the note: kept
               ("A", "week18", "phq9_total", 9, 7.0),             # before the note: blank
               ("A", "month12", "phq9_total", None, 8.0)]         # undated: blank
    sample, _, _ = step.build(_tables(notes, surveys, index_day=[10]))
    row = sample.iloc[0]
    assert (row["phq9_total_baseline"], row["phq9_total_week6"]) == (5.0, 6.0)
    assert pd.isna(row["phq9_total_week18"]) and pd.isna(row["phq9_total_month12"])
    assert pd.isna(row["day_week18"]) and row["day_week6"] == 10


def test_inclusion_rules_and_flow():
    long_note = " ".join(["word"] * config.MIN_WORDS)
    window = config.BASELINE_WINDOW_DAYS
    notes = _notes([(p, str(i), 1, 0, "Completed", long_note, 0) for i, p in enumerate("ABCDF")]
                   + [("E", "9", 1, 0, "Completed", "too short", 0)])
    surveys = [("A", "baseline", "phq9_total", window, 1.0), ("B", "baseline", "phq9_total", -window, 1.0),
               ("C", "baseline", "phq9_total", window + 1, 1.0), ("E", "baseline", "phq9_total", 0, 1.0),
               ("F", "baseline", "phq9_total", None, 1.0)]            # undated baseline; D has no surveys
    sample, _, flow = step.build(_tables(notes, surveys))
    assert sample.set_index("person")["analysis"].to_dict() == dict(A=True, B=True, C=False, D=False, E=False,
                                                                    F=False)
    assert flow["n"].tolist() == [6, 6, 6, 5, 2]


def test_runs_on_the_synthetic_folder(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path)])
    step.main()
    sample = pd.read_csv(tmp_path / "sample.csv")
    flow = pd.read_csv(tmp_path / "flow.csv")
    assert sample["person"].is_unique and len(sample) == flow["n"].iloc[0]
    assert flow["n"].is_monotonic_decreasing
    assert len(pd.read_csv(tmp_path / "index_notes.csv")) == sample["visit"].notna().sum()
