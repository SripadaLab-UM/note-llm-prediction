# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 01: index notes, inclusion rules and survey scores, one row per participant.

    python 01_build_sample.py <input folder> <output folder>

Writes to the output folder:
    sample.csv       one row per participant: index visit, note length, inclusion flags, survey scores and days
    index_notes.csv  the index note text, the visit's notes joined in order
    flow.csv         participants left after each inclusion rule
"""
import argparse
from pathlib import Path

import pandas as pd

import config
import schema
from inputs import read_inputs

SEPARATOR = "\n\n----- next note for this visit -----\n\n"   # between the notes of one visit
LATER_WAVES = ["week6", "week18", "month12"]


def index_visits(notes: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    """Notes of each participant's index visit: the completed visit on their index day, the smallest visit number
    if there are several (then the smaller code as text, so one visit is kept)."""
    index_day = notes["person"].map(participants.set_index("person")["index_day"])
    done = notes[(notes["status"].str.strip().str.lower() == "completed") & (notes["day"] == index_day)].copy()
    done = done.assign(number=pd.to_numeric(done["visit"])).sort_values(["number", "visit"])
    first = done.groupby("person")["visit"].transform("first")
    return done[done["visit"] == first].drop(columns="number")


def _first(values: pd.Series):
    """Value in the first note, blank or not."""
    return values.iloc[0]


def join_notes(visit_notes: pd.DataFrame) -> pd.DataFrame:
    """One row per index visit: notes joined in order, words counted in the notes, visit details from the first
    note, ambient if any note was written with ambient documentation."""
    ordered = visit_notes.sort_values(["person", "note_order"])
    return ordered.groupby("person").agg(
        visit=("visit", _first),
        note_day=("day", _first),
        notes=("text", "size"),
        words=("text", lambda texts: sum(len(t.split()) for t in texts)),
        text=("text", SEPARATOR.join),
        visit_type=("visit_type", _first),
        department=("department", _first),
        department_type=("department_type", _first),
        ambient=("ambient", "max"),
    ).reset_index()


def survey_scores(surveys: pd.DataFrame, note_day: pd.Series) -> pd.DataFrame:
    """One row per participant: `<measure>_<wave>` scores and `day_<wave>` days. A later wave counts only if it
    is dated on or after the note day; earlier or undated later waves are left blank."""
    scores = surveys.pivot(index="person", columns=["wave", "measure"], values="value")
    days = surveys.groupby(["person", "wave"])["day"].first().unstack()
    days = days.reindex(columns=schema.WAVES).astype("Int64")
    note = note_day.reindex(days.index)
    for wave in LATER_WAVES:
        before = ~(days[wave] >= note).fillna(False).astype(bool)
        days.loc[before, wave] = pd.NA
        scores.loc[before, [c for c in scores.columns if c[0] == wave]] = float("nan")
    scores.columns = [f"{measure}_{wave}" for wave, measure in scores.columns]
    days.columns = [f"day_{wave}" for wave in days.columns]
    return scores.join(days)


def build(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The sample table, the index notes and the sample flow."""
    participants, notes = tables["participants"], tables["notes"]
    index = join_notes(index_visits(notes, participants))
    sample = participants[["person"]].merge(index.drop(columns="text"), on="person", how="left")
    sample[["notes", "words"]] = sample[["notes", "words"]].astype("Int64")
    scores = survey_scores(tables["surveys"], index.set_index("person")["note_day"])
    sample = sample.merge(scores, left_on="person", right_index=True, how="left")
    sample["eligible"] = (sample["words"] >= config.MIN_WORDS).fillna(False).astype(bool)
    gap = (sample["day_baseline"] - sample["note_day"]).abs()
    sample["analysis"] = sample["eligible"] & (gap <= config.BASELINE_WINDOW_DAYS).fillna(False).astype(bool)
    flow = pd.DataFrame([
        ("participants", len(sample)),
        ("with a note", sample["person"].isin(notes["person"]).sum()),
        ("completed visit on the index day", sample["visit"].notna().sum()),
        (f"note of at least {config.MIN_WORDS} words", sample["eligible"].sum()),
        (f"baseline survey within {config.BASELINE_WINDOW_DAYS} days of the note", sample["analysis"].sum()),
    ], columns=["step", "n"])
    return sample, index[["person", "visit", "text"]], flow


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("outputs", type=Path)
    a = ap.parse_args()
    sample, index_notes, flow = build(read_inputs(a.inputs, ["participants", "notes", "surveys"]))
    a.outputs.mkdir(parents=True, exist_ok=True)
    sample.to_csv(a.outputs / "sample.csv", index=False)
    index_notes.to_csv(a.outputs / "index_notes.csv", index=False)
    flow.to_csv(a.outputs / "flow.csv", index=False)
    print(flow.to_string(index=False))


if __name__ == "__main__":
    main()
