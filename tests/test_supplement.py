# SPDX-License-Identifier: GPL-3.0-or-later
"""Steps 11 and 12."""

import importlib

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

import config
import schema

step = importlib.import_module("11_supplement")
figures = importlib.import_module("12_supplement_figures")
first = importlib.import_module("01_build_sample")


def test_interaction_p_is_the_f_test_of_the_product_terms():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(dict(x=rng.normal(size=150), z=rng.normal(size=150), g=rng.integers(0, 3, 150)))
    frame["y"] = frame["x"] * (1 + 0.4 * frame["g"]) + frame["z"] + rng.normal(size=150)
    full = smf.ols("y ~ z + x * C(g)", data=frame).fit()
    base = smf.ols("y ~ z + x + C(g)", data=frame).fit()
    expected = full.compare_f_test(base)[1]
    p = step.interaction_p(frame["y"], frame["x"], frame[["z"]], step.dummies(frame["g"]))
    assert p == pytest.approx(expected)


def test_interaction_p_blank_with_one_group():
    rng = np.random.default_rng(1)
    assert np.isnan(step.interaction_p(rng.normal(size=30), rng.normal(size=30), np.empty((30, 0)),
                                       step.dummies(pd.Series(["a"] * 30))))


def test_partial_blank_unless_more_than_k_plus_five():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(8, 3))
    assert np.isnan(step.partial(rng.normal(size=8), rng.normal(size=8), Z)["r"])      # 8 <= 3 + 5
    Z = rng.normal(size=(9, 3))
    assert np.isfinite(step.partial(rng.normal(size=9), rng.normal(size=9), Z)["r"])


def test_tobit_recovers_a_censored_slope():
    rng = np.random.default_rng(3)
    x = rng.normal(size=2000)
    y = np.maximum(1 + 2 * x + rng.normal(size=2000), 0)
    _, estimates, _ = step.tobit(y, x[:, None], 0)
    assert estimates[1] == pytest.approx(2, abs=0.1) and np.exp(estimates[-1]) == pytest.approx(1, abs=0.1)


def test_ordinal_partial_spearman_is_close_to_spearman_without_real_covariates():
    rng = np.random.default_rng(4)
    x = rng.integers(0, 6, 400).astype(float)
    y = np.clip(x + rng.integers(-2, 3, 400), 0, 8).astype(float)
    noise = rng.normal(size=(400, 1)) * 1e-3
    r = np.corrcoef(step.psr(x, noise), step.psr(y, noise))[0, 1]
    assert r == pytest.approx(spearmanr(x, y)[0], abs=0.01)


def test_visit_labels():
    labels = step.visit_labels(pd.Series(["NEW PATIENT VIDEO", "PERINATAL NEW", "PHONE VISIT", None,
                                          "SOCIAL WORK DEPRESSION", "NEW PATIENT"]))
    assert labels["visit format"].tolist()[:2] == ["Video", "In person"] and pd.isna(labels["visit format"].iloc[2])
    assert pd.isna(labels["visit format"].iloc[3]) and pd.isna(labels["service"].iloc[3])
    assert labels["service"].tolist()[4] == "Social work"                   # first match in SERVICES wins
    assert labels["service"].tolist()[1] == "Perinatal" and labels["service"].tolist()[5] == step.GENERAL


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """Step 01 on 300 made-up people, with three visit formats and a rare race answer."""
    import make_synthetic
    folder = tmp_path_factory.mktemp("supplement")
    for name, table in make_synthetic.make(people=300, seed=1).items():
        table[list(schema.TABLES[name]["columns"])].to_csv(folder / f"{name}.csv", index=False)
    out = tmp_path_factory.mktemp("supplement01")
    monkey = pytest.MonkeyPatch()
    monkey.setattr("sys.argv", ["01_build_sample.py", str(folder), str(out)])
    first.main()
    monkey.undo()
    sample = pd.read_csv(out / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    sample["visit_type"] = np.array(["NEW PATIENT VIDEO", "PERINATAL NEW", "NEW PATIENT"])[np.arange(len(sample)) % 3]
    tables = step.read_inputs(folder, ["participants", "llm_items", "llm_global"])
    rare = sample.loc[sample["analysis"], "person"].iloc[:3]
    tables["participants"].loc[tables["participants"]["person"].isin(rare), "race"] = "Rare answer"
    return folder, out, sample, tables


def test_every_group_kept_and_tiny_groups_left_out_of_the_test(study):
    _, _, sample, tables = study
    prepared = step.prepare(sample, tables)
    labels = step.group_labels(prepared)
    assert "Rare answer" in set(labels["race"])                                # no merging of small groups
    rows = pd.DataFrame(step.by_group(prepared, "race", labels["race"]))
    prediction = rows[(rows["result"] == "prediction") & (rows["level"] == "Rare answer")]
    assert prediction["r"].isna().all()                                        # too few for the covariates
    test = rows[(rows["level"] == step.INTERACTION) & (rows["result"] == "prediction")]
    estimable = rows[(rows["result"] == "prediction") & (rows["level"] != step.INTERACTION) & rows["r"].notna()]
    for _, row in test.iterrows():
        levels = estimable[(estimable["questionnaire"] == row["questionnaire"]) & (estimable["wave"] == row["wave"])]
        assert row["groups"] == levels["level"].nunique()


def test_group_partial_r_is_step07s_within_the_group(study):
    _, _, sample, tables = study
    prepared = step.prepare(sample, tables)
    labels = step.group_labels(prepared)["gender"]
    rows = pd.DataFrame(step.by_group(prepared, "gender", labels)).set_index(["level", "result", "questionnaire",
                                                                              "wave"])
    frame, covariates = step.frames(prepared)[("phq9", "week6")]
    chosen = frame[labels.reindex(frame.index) == "Female"]
    expected = step.stats.partial_r(chosen["outcome"].to_numpy(), chosen["score"].to_numpy(),
                                    chosen[covariates].to_numpy())
    row = rows.loc[("Female", "prediction", "phq9", "week6")]
    assert row["n"] == expected["n"] and row["r"] == pytest.approx(expected["r"])


def test_steps_11_and_12_run(study, tmp_path, monkeypatch):
    folder, out, sample, _ = study
    sample.to_csv(out / "sample.csv", index=False)
    monkeypatch.setattr(step, "auc_gain", lambda study, people: {w: dict(n=50, events=10, auc_gain=0.01)
                                                                 for w in config.OUTCOME_WAVES})
    monkeypatch.setattr("sys.argv", ["11_supplement.py", str(folder), str(out), str(tmp_path / "out")])
    step.main()
    for name in ("pansi_floor", "global_rating", "global_rating_bins", "subgroups", "setting_casemix", "visit_type",
                 "visit_casemix"):
        assert len(pd.read_csv(tmp_path / "out" / f"{name}.csv")) > 0
    floor = pd.read_csv(tmp_path / "out" / "pansi_floor.csv")
    assert floor.loc[floor["questionnaire"] == "pansi_neg", "tobit_p"].notna().all()
    visit = pd.read_csv(tmp_path / "out" / "visit_type.csv")
    adjusted = visit[(visit["level"] == step.SETTING_ADJUSTED) & (visit["result"] == "agreement")]
    phq9 = adjusted[adjusted["questionnaire"] == "phq9"]
    assert phq9["p"].notna().all() and phq9["p_adjusted"].notna().all()
    casemix = pd.read_csv(tmp_path / "out" / "setting_casemix.csv")
    people = casemix[casemix["measure"] == "participants"].set_index("setting")["value"]
    assert people["all settings"] == people.drop("all settings").sum()

    monkeypatch.setattr("sys.argv", ["12_supplement_figures.py", str(tmp_path / "out"), str(tmp_path / "results")])
    figures.main()
    for name in ("floor", "floor_tobit", "floor_split", "global", "global_table", "subgroups",
                 "subgroups_interaction", "subgroups_agreement", "setting", "setting_casemix", "visit_format",
                 "visit_service", "visit_casemix"):
        assert (tmp_path / "results" / f"supplement_{name}.png").stat().st_size > 0
        assert (tmp_path / "results" / f"supplement_{name}_data.csv").exists()
    services = pd.read_csv(tmp_path / "results" / "supplement_visit_casemix_data.csv")
    assert {"Video", "In person", "Perinatal", "General"} <= {c.replace("\n", " ") for c in services.columns}
