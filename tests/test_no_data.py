# This file is part of note-llm-prediction.
# tests/test_no_data.py
# Author(s): Aman Taxali.
# Created: 2026-12-03
# Last Modified: 2026-12-03
# Summary: Fails if any data file is tracked in git, so study data cannot enter the repository by accident.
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

import subprocess

from conftest import ROOT

DATA_ENDINGS = (".csv", ".tsv", ".txt", ".pkl", ".pickle", ".parquet", ".jsonl", ".xlsx", ".xls", ".sav", ".dta")
ALLOWED = {"requirements.txt", "LICENSE"}


def test_no_data_files_tracked():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    data = [f for f in tracked.splitlines() if f.lower().endswith(DATA_ENDINGS) and f not in ALLOWED]
    assert data == [], f"data files are tracked in git: {data}"
