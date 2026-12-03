# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test setup: the repository root on the import path and a small made-up input folder."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))


@pytest.fixture(scope="session")
def synthetic_folder(tmp_path_factory):
    """A made-up input folder for 20 people, written once per test session."""
    import make_synthetic
    import schema
    folder = tmp_path_factory.mktemp("synthetic")
    for name, table in make_synthetic.make(people=20, seed=0).items():
        table[list(schema.TABLES[name]["columns"])].to_csv(folder / f"{name}.csv", index=False)
    return folder
