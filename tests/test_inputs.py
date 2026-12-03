# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks that inputs.py accepts a folder matching schema.py, rejects broken ones, and that docs/data.md describes every column."""

import shutil

import pandas as pd
import pytest

import schema
from conftest import ROOT
from inputs import InputError, read_inputs


def test_synthetic_folder_matches_schema(synthetic_folder):
    tables = read_inputs(synthetic_folder)
    assert set(tables) == set(schema.TABLES)
    assert tables["participants"]["person"].is_unique
    assert str(tables["notes"]["ambient"].dtype) == "Int64"


def test_data_dictionary_lists_every_column():
    text = (ROOT / "docs" / "data.md").read_text()
    for name, spec in schema.TABLES.items():
        assert f"`{name}.csv`" in text
        for column in spec["columns"]:
            assert f"`{column}`" in text, f"docs/data.md does not describe {name}.{column}"
    for measure in schema.MEASURES:
        assert f"`{measure}`" in text


def _broken(folder, tmp_path, table, change):
    """Copy the folder, apply `change` to one table, and return the copy."""
    copy = tmp_path / "broken"
    shutil.copytree(folder, copy)
    frame = pd.read_csv(copy / f"{table}.csv", dtype=str, keep_default_na=False)
    change(frame).to_csv(copy / f"{table}.csv", index=False)
    return copy


@pytest.mark.parametrize("table, change, message", [
    ("notes", lambda f: f.drop(columns="text"), "missing columns"),
    ("notes", lambda f: f.assign(ambient="2"), "not of type flag"),
    ("notes", lambda f: pd.concat([f, f.head(1)]), "repeat the key"),
    ("surveys", lambda f: f.assign(measure="phq_total"), "values not allowed"),
    ("surveys", lambda f: f.assign(value=f["value"].where(f["measure"] != "phq9_total", "28")),
     "values of phq9_total outside 0 to 27"),
    ("participants", lambda f: f.assign(person=""), "blank values in a required column"),
    ("llm_items", lambda f: f.assign(item="1.5"), "not of type int"),
    ("participants", lambda f: f.assign(age="inf"), "not of type float"),
    ("notes", lambda f: f.assign(person=" " + f["person"]), "start or end with a space"),
    ("surveys", lambda f: f.assign(day=range(len(f))), "more than one day"),
    ("llm_global", lambda f: f.assign(visit="V99999Z"), "not in notes.csv"),
    ("deid_spans", lambda f: f.assign(person="S9999"), "not in participants.csv"),
    ("llm_items", lambda f: f.assign(item=f["item"].where(f["questionnaire"] != "pansi_neg", "2")),
     "not in schema.ITEMS"),
    ("notes", lambda f: f.drop(columns="person"), "missing columns"),
    ("llm_items", lambda f: f.drop(columns="visit"), "missing columns"),
    ("notes", lambda f: f.assign(note_order="99999999999999999999"), "not of type int"),
    ("notes", lambda f: f.assign(text="   "), "blank values in a required column"),
    ("participants", lambda f: f.assign(hispanic="maybe"), "values not allowed"),
    ("surveys", lambda f: f.assign(value=f["value"].where(f["measure"] != "pcl5_asked", "0.5")),
     "values of pcl5_asked not 0 or 1"),
])
def test_broken_folder_is_rejected(synthetic_folder, tmp_path, table, change, message):
    with pytest.raises(InputError, match=message):
        read_inputs(_broken(synthetic_folder, tmp_path, table, change))


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(InputError, match="not found"):
        read_inputs(tmp_path, ["notes"])


def test_file_not_utf8_is_reported(synthetic_folder, tmp_path):
    folder = _broken(synthetic_folder, tmp_path, "notes", lambda f: f)
    (folder / "notes.csv").write_bytes("person\n\xe9\n".encode("latin-1"))
    with pytest.raises(InputError, match="not UTF-8"):
        read_inputs(folder, ["notes"])


def test_empty_list_reads_nothing(tmp_path):
    assert read_inputs(tmp_path, []) == {}
