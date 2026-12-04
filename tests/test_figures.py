# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 10 on small hand-made step outputs."""

import importlib

import pandas as pd

import config

step = importlib.import_module("10_figures")
QUESTIONNAIRES = list(step.QUESTIONNAIRES)


def _outputs(folder):
    est = dict(n=100, r=0.3, lo=0.1, hi=0.5, p=0.01)
    pd.DataFrame([dict(sample=s, questionnaire=q, wave=w, covariates=c, **est)
                  for s in ("analysis", "baseline before the note") for q in QUESTIONNAIRES for w in step.WAVES
                  for c in ("own baseline", "+ demographics")]).to_csv(folder / "prediction.csv", index=False)
    pd.DataFrame([dict(version=v, questionnaire=q, score="item sum", **est,
                       **{f"{k}_adjusted": val for k, val in est.items()})
                  for v in step.VERSIONS for q in QUESTIONNAIRES]).to_csv(folder / "concurrent.csv", index=False)
    pd.DataFrame([dict(questionnaire=q, decile=d, n=10, self_report=d, llm=d / 2, llm_lo=d / 2 - 1,
                       llm_hi=d / 2 + 1) for q in QUESTIONNAIRES for d in range(1, 11)]).to_csv(
        folder / "concurrent_bins.csv", index=False)
    pd.DataFrame([dict(group=g, wave=w, n=300, events=40, auc_without=0.7, auc_with=0.75, gain=0.05, lo=0.01,
                       hi=0.09, p=0.02) for g in ("all", "no ideation at baseline") for w in step.WAVES]).to_csv(
        folder / "ideation.csv", index=False)


def test_each_figure_and_its_data(tmp_path, monkeypatch):
    _outputs(tmp_path)
    monkeypatch.setattr("sys.argv", ["10_figures.py", str(tmp_path), str(tmp_path / "results")])
    step.main()
    results = tmp_path / "results"
    for name in ("figure1", "figure2", "figure3", "figure4"):
        assert (results / f"{name}.png").stat().st_size > 0
    assert not (results / "efigure1.png").exists()                  # step 09 outputs absent: skipped
    figure1 = pd.read_csv(results / "figure1_data.csv")
    assert set(figure1["covariates"]) == {"+ demographics"} and len(figure1) == 2 * 4 * 2
    assert len(pd.read_csv(results / "figure2_data.csv")) == 40
    assert len(pd.read_csv(results / "figure4_data.csv")) == 4
    tables = (results / "tables.md").read_text()
    assert "PHQ-9 | 100 | 0.30 [0.10, 0.50]" in tables
    assert config.PRIMARY_VERSION in step.VERSIONS
