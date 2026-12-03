# This file is part of note-llm-prediction.
# tests/test_inputs.py
# Author(s): Aman Taxali.
# Created: 2026-12-03
# Last Modified: 2026-12-03
# Summary: Checks that inputs.py accepts a folder matching schema.py, rejects broken ones, and that docs/data.md describes every column.
# Notes: See README file for documentation and full license information.
#
# Copyright © 2026 The Regents of the University of Michigan
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.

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
])
def test_broken_folder_is_rejected(synthetic_folder, tmp_path, table, change, message):
    with pytest.raises(InputError, match=message):
        read_inputs(_broken(synthetic_folder, tmp_path, table, change))


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(InputError, match="not found"):
        read_inputs(tmp_path, ["notes"])
