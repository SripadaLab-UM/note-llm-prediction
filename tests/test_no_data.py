# SPDX-License-Identifier: GPL-3.0-or-later
"""Fails if any data file is tracked in git, so study data cannot enter the repository by accident."""

import re
import subprocess

from conftest import ROOT

# Same file types as .gitignore.
DATA_ENDINGS = (".csv", ".tsv", ".txt", ".pkl", ".pickle", ".parquet", ".feather", ".json", ".jsonl", ".xlsx",
                ".xls", ".sav", ".dta", ".rds", ".rdata", ".npy", ".npz", ".gz", ".zip", ".ipynb")
ALLOWED = {"requirements.txt", "requirements-deid.txt", "LICENSE"}
# The aggregate values behind each figure and table (.gitignore: !results/*.csv), and nothing else in results/.
RESULTS = re.compile(r"results/[a-z0-9_]+_data\.csv")


def test_no_data_files_tracked():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    data = [f for f in tracked.splitlines() if f.lower().endswith(DATA_ENDINGS) and f not in ALLOWED
            and not RESULTS.fullmatch(f)]
    assert data == [], f"data files are tracked in git: {data}"
