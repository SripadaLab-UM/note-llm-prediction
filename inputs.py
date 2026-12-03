# SPDX-License-Identifier: GPL-3.0-or-later
"""Read the clean input folder and check it against `schema.py`.

    from inputs import read_inputs
    tables = read_inputs("path/to/folder")          # all tables
    notes = read_inputs("path/to/folder", ["notes"])["notes"]

A table that breaks the schema stops the run with a list of every problem found, so no analysis runs on a
folder it does not describe.
"""
from pathlib import Path

import numpy as np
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
    ("participants", "hispanic"): {"yes", "no"},
}
# Survey measures that are flags: 0 or 1, nothing in between.
FLAG_MEASURES = {"pcl5_asked"}
# Largest whole number a float holds exactly.
MAX_INT = 2 ** 53


class InputError(ValueError):
    """The input folder does not match the schema."""


def _convert(values: pd.Series, kind: str) -> tuple[pd.Series, int]:
    """Convert one column to its schema type. Returns the column and the number of values that did not convert;
    those become blank in the returned column."""
    base = kind.rstrip("?")
    if base == "str":
        values = values.astype("string")
        return values.mask(values.str.strip() == ""), 0   # only spaces counts as blank
    numbers = pd.to_numeric(values, errors="coerce")
    invalid = values.notna() & ~np.isfinite(numbers.fillna(np.inf))   # text, or infinite
    if base == "int":
        invalid |= numbers.notna() & ((numbers != numbers.round()) | (numbers.abs() > MAX_INT))
    if base == "flag":
        invalid |= numbers.notna() & ~numbers.isin([0, 1])
    numbers = numbers.mask(invalid)
    return (numbers.astype("Int64") if base in ("int", "flag") else numbers.astype("float64")), int(invalid.sum())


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
        blank = int(table[column].isna().sum()) - bad
        if bad:
            problems.append(f"{name}.{column}: {bad} values are not of type {kind.rstrip('?')}")
        if blank and not kind.endswith("?"):
            problems.append(f"{name}.{column}: {blank} blank values in a required column")
    for column in spec["key"]:
        # Spaces around a code would make two spellings of one participant or visit.
        text = table[column].dropna().astype(str)
        padded = int((text != text.str.strip()).sum())
        if padded:
            problems.append(f"{name}.{column}: {padded} values start or end with a space")
    for (table_name, column), allowed in ALLOWED.items():
        if table_name == name:
            unknown = set(table[column].dropna()) - allowed
            if unknown:
                problems.append(f"{name}.{column}: values not allowed {sorted(unknown)[:10]}")
    if name == "surveys":
        for measure, (low, high) in schema.MEASURES.items():
            values = table.loc[table["measure"] == measure, "value"].dropna()
            outside = int(((values < low) | (values > high)).sum())
            if outside:
                problems.append(f"surveys.value: {outside} values of {measure} outside {low} to {high}")
            if measure in FLAG_MEASURES and not values.isin([0, 1]).all():
                problems.append(f"surveys.value: {int((~values.isin([0, 1])).sum())} values of {measure} not 0 or 1")
        # Every measure of one wave comes from one survey, so it has one completion day.
        days = table.groupby(["person", "wave"])["day"].nunique(dropna=False)
        if (days > 1).any():
            problems.append(f"surveys.day: {int((days > 1).sum())} participant-waves have more than one day")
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


def _check_links(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Codes that point to a row in another table must find it: every participant is in participants.csv, and
    every rated visit is in notes.csv. Checked only between tables that were read."""
    problems = []
    # Tables with missing columns are already reported; they are left out here.
    tables = {n: t for n, t in tables.items() if set(schema.TABLES[n]["columns"]) <= set(t.columns)}
    if "participants" in tables:
        known = set(tables["participants"]["person"].dropna())
        for name, table in tables.items():
            unknown = set(table["person"].dropna()) - known
            if name != "participants" and unknown:
                problems.append(f"{name}.person: {len(unknown)} participants not in participants.csv")
    if "notes" in tables:
        visits = set(zip(tables["notes"]["person"], tables["notes"]["visit"]))
        for name in ("llm_items", "llm_global", "mask_replies", "deid_spans"):
            if name in tables:
                rated = set(zip(tables[name]["person"], tables[name]["visit"]))
                if rated - visits:
                    problems.append(f"{name}.visit: {len(rated - visits)} participant visits not in notes.csv")
    return problems


def read_inputs(folder, names=None) -> dict[str, pd.DataFrame]:
    """Read the named tables (all by default) from `folder`, check them, and return them by name."""
    folder = Path(folder)
    tables, problems = {}, []
    for name in schema.TABLES if names is None else names:
        path = folder / f"{name}.csv"
        if not path.exists():
            problems.append(f"{name}: file {path.name} not found in {folder}")
            continue
        # Every column is read as text first so that the schema, not pandas, decides each type.
        try:
            raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
        except UnicodeDecodeError:
            problems.append(f"{name}: {path.name} is not UTF-8 text")
            continue
        tables[name], found = check_table(name, raw)
        problems += found
    problems += _check_links(tables)
    if problems:
        raise InputError("The input folder does not match schema.py:\n  " + "\n  ".join(problems))
    return tables
