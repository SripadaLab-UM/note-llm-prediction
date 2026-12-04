# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 08 on the synthetic folder, and on made-up arrays with fewer folds and resamples."""

import importlib

import numpy as np
import pandas as pd
import pytest

import config

step = importlib.import_module("08_suicidal_ideation")
first = importlib.import_module("01_build_sample")


@pytest.fixture
def inputs(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str},
                         keep_default_na=False, na_values=[""])
    return sample, step.read_inputs(synthetic_folder, ["participants", "llm_items", "llm_global"])


def test_cells(inputs):
    sample, tables = inputs
    cells = {(group, wave): (X0, X1, y) for group, wave, X0, X1, y in step.cells(sample, tables)}
    assert set(cells) == {(g, w) for g in step.GROUPS for w in config.OUTCOME_WAVES}
    for (group, wave), (X0, X1, y) in cells.items():
        assert X0.shape[1] == len(step.GROUPS[group]) and X1.shape[1] == X0.shape[1] + 1
        assert (X1[:, :-1] == X0).all() and set(y) <= {0, 1}
        new_onset = cells[("no ideation at baseline", wave)][0]
        assert len(new_onset) == int((cells[("all", wave)][0][:, 0] <= config.IDEATION_THRESHOLD).sum())
    X0, _, _ = cells[("all", config.OUTCOME_WAVES[0])]
    baseline = sample[sample["analysis"]].set_index("person")["pansi_neg_total_baseline"]
    assert set(X0[:, 0]) <= set(baseline.dropna())          # first column is the baseline total


def test_fewest_events_for_ten_by_ten_folds():
    assert step.fewest() == 12                                  # 12 - 2 in the held-out fold = 10 per training fold


def test_too_few_events_leave_the_cell_blank(inputs, monkeypatch):
    sample, tables = inputs
    monkeypatch.setattr(step, "fewest", lambda: 10 ** 6)
    table = step.build(sample, tables)
    assert len(table) == len(step.GROUPS) * len(config.OUTCOME_WAVES)
    assert table["gain"].isna().all() and (table["n"] > 0).all()


def test_writes_a_row_per_cell(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr(step, "fewest", lambda: 10 ** 6)
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    monkeypatch.setattr("sys.argv", ["08_suicidal_ideation.py", str(synthetic_folder), str(tmp_path / "01"),
                                     str(tmp_path / "08")])
    step.main()
    table = pd.read_csv(tmp_path / "08" / "ideation.csv")
    assert list(table.columns) == step.COLUMNS and len(table) == len(step.GROUPS) * len(config.OUTCOME_WAVES)


def test_row_on_made_up_data(monkeypatch):
    for name, value in dict(CV_FOLDS=5, CV_REPEATS=2, INNER_FOLDS=3, PENALTY_GRID=(-4, 2, 5),
                            BOOTSTRAP_RESAMPLES=10).items():
        monkeypatch.setattr(config, name, value)
    rng = np.random.default_rng(1)
    X0 = rng.normal(size=(200, 2))
    score = rng.normal(size=200)
    y = (X0[:, 0] + score + rng.normal(size=200) > 0.5).astype(int)
    X1 = np.column_stack([X0, score])
    monkeypatch.setattr(step, "cells", lambda sample, tables: iter([("all", "week6", X0, X1, y)]))
    row = step.build(None, None).iloc[0]
    assert np.isclose(row["gain"], row["auc_with"] - row["auc_without"]) and row["gain"] > 0
    assert row["n"] == 200 and row["events"] == y.sum() and row["redraws"] == 0
    assert row["lrt_df"] == 1 and row["lrt_p"] < 0.001 and row["c_without"] > 0 and row["c_with"] > 0
