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


def test_too_few_events_leave_the_cell_blank(inputs, monkeypatch):
    sample, tables = inputs
    monkeypatch.setattr(config, "CV_FOLDS", 10 ** 6)
    table = step.build(sample, tables)
    assert len(table) == len(step.GROUPS) * len(config.OUTCOME_WAVES) * len(step.MODELS)
    assert table["gain"].isna().all() and (table["n"] > 0).all()


def test_rows_on_made_up_data(monkeypatch):
    for name, value in dict(CV_FOLDS=5, CV_REPEATS=2, INNER_FOLDS=3, PENALTY_GRID=(-4, 2, 5),
                            BOOTSTRAP_RESAMPLES=10).items():
        monkeypatch.setattr(config, name, value)
    rng = np.random.default_rng(1)
    X0 = rng.normal(size=(200, 2))
    score = rng.normal(size=200)
    y = (X0[:, 0] + score + rng.normal(size=200) > 0.5).astype(int)
    X1 = np.column_stack([X0, score])
    monkeypatch.setattr(step, "cells", lambda sample, tables: iter([("all", "week6", X0, X1, y)]))
    table = step.build(None, None).set_index("model")
    assert list(table.index) == list(step.MODELS)
    assert np.allclose(table["gain"], table["auc_with"] - table["auc_without"])
    assert (table["gain"] > 0).all() and (table["n"] == 200).all() and (table["events"] == y.sum()).all()
    assert table["lrt_p"].nunique() == 1 and table.loc["unpenalized", "lrt_p"] < 0.001
    assert table["c_with"].notna().tolist() == [True, False, False]
