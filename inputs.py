# This file is part of note-llm-prediction.
# inputs.py
# Author(s): Aman Taxali.
# Created: 2026-12-03
# Last Modified: 2026-12-03
# Summary: Reads the clean input folder and checks every table against schema.py.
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

"""Read the clean input folder and check it against `schema.py`.

    from inputs import read_inputs
    tables = read_inputs("path/to/folder")          # all tables
    notes = read_inputs("path/to/folder", ["notes"])["notes"]

A table that breaks the schema stops the run with a list of every problem found, so no analysis runs on a
folder it does not describe.
"""
from pathlib import Path

import pandas as pd

import schema

### Allowed values for columns with a fixed vocabulary ###
ALLOWED = {
    ("surveys", "wave"): set(schema.WAVES),
    ("surveys", "measure"): set(schema.MEASURES),
    ("llm_items", "version"): set(schema.VERSIONS),
    ("llm_items", "questionnaire"): set(schema.QUESTIONNAIRES),
    ("llm_global", "version"): set(schema.VERSIONS),
    ("llm_global", "questionnaire"): set(schema.QUESTIONNAIRES),
    ("mask_replies", "pass"): {"scores", "assessment"},
}


class InputError(ValueError):
    """The input folder does not match the schema."""


def _convert(values: pd.Series, kind: str) -> tuple[pd.Series, int]:
    """Convert one column to its schema type. Returns the column and the number of values that did not convert."""
    base = kind.rstrip("?")
    if base == "str":
        return values.astype("string"), 0
    numbers = pd.to_numeric(values, errors="coerce")
    bad = int((numbers.isna() & values.notna()).sum())
    if base in ("int", "flag"):
        not_whole = numbers.notna() & (numbers != numbers.round())
        not_flag = numbers.notna() & ~numbers.isin([0, 1]) if base == "flag" else not_whole & False
        bad += int((not_whole | not_flag).sum())
        return numbers.mask(not_whole | not_flag).astype("Int64"), bad
    return numbers.astype("float64"), bad


def check_table(name: str, table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Check one table and convert its columns. Returns the converted table and a list of problems (empty if none)."""
    spec = schema.TABLES[name]
    problems = []
    missing = [c for c in spec["columns"] if c not in table.columns]
    extra = [c for c in table.columns if c not in spec["columns"]]
    if missing:
        problems.append(f"{name}: missing columns {missing}")
    if extra:
        problems.append(f"{name}: columns not in the schema {extra}")
    if missing:
        return table, problems
    table = table[list(spec["columns"])].copy()
    for column, (kind, _) in spec["columns"].items():
        table[column], bad = _convert(table[column], kind)
        if bad:
            problems.append(f"{name}.{column}: {bad} values are not of type {kind.rstrip('?')}")
        if not kind.endswith("?") and table[column].isna().any():
            problems.append(f"{name}.{column}: {int(table[column].isna().sum())} blank values in a required column")
    for (table_name, column), allowed in ALLOWED.items():
        if table_name == name:
            unknown = set(table[column].dropna()) - allowed
            if unknown:
                problems.append(f"{name}.{column}: values not allowed {sorted(unknown)[:10]}")
    if name == "surveys":
        for measure, (low, high) in schema.MEASURES.items():
            values = table.loc[table["measure"] == measure, "value"].dropna()
            outside = int(((values < low) | (values > high)).sum()) if low is not None else 0
            if outside:
                problems.append(f"surveys.value: {outside} values of {measure} outside {low} to {high}")
    if "item" in table and "questionnaire" in table:
        valid = {(q, i) for q, items in schema.ITEMS.items() for i in items}
        pairs = zip(table["questionnaire"], table["item"])
        unknown = sum(1 for q, i in pairs if pd.notna(i) and (q, int(i)) not in valid)
        if unknown:
            problems.append(f"{name}.item: {unknown} item numbers not in schema.ITEMS for their questionnaire")
    duplicated = int(table.duplicated(spec["key"]).sum())
    if duplicated:
        problems.append(f"{name}: {duplicated} rows repeat the key {spec['key']}")
    return table, problems


def read_inputs(folder, names=None) -> dict[str, pd.DataFrame]:
    """Read the named tables (all by default) from `folder`, check them, and return them by name."""
    folder = Path(folder)
    tables, problems = {}, []
    for name in names or schema.TABLES:
        path = folder / f"{name}.csv"
        if not path.exists():
            problems.append(f"{name}: file {path.name} not found in {folder}")
            continue
        # Every column is read as text first so that the schema, not pandas, decides each type.
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")
        tables[name], found = check_table(name, raw)
        problems += found
    if problems:
        raise InputError("The input folder does not match schema.py:\n  " + "\n  ".join(problems))
    return tables
