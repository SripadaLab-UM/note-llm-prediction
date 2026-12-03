# This file is part of note-llm-prediction.
# tests/conftest.py
# Author(s): Aman Taxali.
# Created: 2026-12-03
# Last Modified: 2026-12-03
# Summary: Shared test setup: the repository root on the import path and a small made-up input folder.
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
