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
                 "visit_casemix", "rater_models", "model_agreement"):
        assert len(pd.read_csv(tmp_path / "out" / f"{name}.csv")) > 0
    floor = pd.read_csv(tmp_path / "out" / "pansi_floor.csv")
    pansi = floor[floor["questionnaire"] == "pansi_neg"]
    assert pansi.loc[pansi["sample"] == "analysis", "tobit_p"].notna().all()
    assert pansi.loc[pansi["sample"] != "analysis", "tobit_p"].isna().all()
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
                 "visit_service", "visit_casemix", "models", "model_agreement"):
        assert (tmp_path / "results" / f"supplement_{name}.png").stat().st_size > 0
        assert (tmp_path / "results" / f"supplement_{name}_data.csv").exists()
    assert len(pd.read_csv(tmp_path / "results" / "supplement_global_table_data.csv").columns) == 5   # n per score
    services = pd.read_csv(tmp_path / "results" / "supplement_visit_casemix_data.csv")
    assert {"Video", "In person", "Perinatal", "General"} <= {c.replace("\n", " ") for c in services.columns}


def test_rater_models_by_hand(study):
    """Each model alone, the other models' mean and the mean of all, against the baseline survey, on the people every
    model scored; the mean of all is the item sum step 06 uses."""
    _, _, sample, tables = study
    prepared = step.prepare(sample, tables)
    rows = step.rater_models(prepared).set_index(["questionnaire", "score", "model"])
    items = tables["llm_items"]
    items = items[(items["version"] == config.PRIMARY_VERSION) & (items["questionnaire"] == "phq9")]
    grouped = items.groupby(["person", "visit", "model"])["value"]
    sums = grouped.sum().where(grouped.count() == len(schema.ITEMS["phq9"]))   # a score only with every item
    wide = sums.unstack("model").reset_index("visit")[config.RATER_MODELS]
    wide = wide.loc[wide.index.intersection(prepared.people.index)].dropna()
    own = prepared.people.loc[wide.index, f"{config.OWN_BASELINE['phq9']}_baseline"]
    wide, own = wide[own.notna()], own[own.notna()]
    first_model = config.RATER_MODELS[0]
    assert rows.loc[("phq9", "alone", first_model), "r"] == pytest.approx(np.corrcoef(wide[first_model], own)[0, 1])
    others = wide.drop(columns=first_model).mean(axis=1)
    assert rows.loc[("phq9", "without", first_model), "r"] == pytest.approx(np.corrcoef(others, own)[0, 1])
    everyone = rows.loc[("phq9", "all", "mean of all")]
    item_sum = step.score_of(prepared, "phq9").reindex(wide.index)
    assert everyone["r"] == pytest.approx(np.corrcoef(item_sum, own)[0, 1]) and everyone["n"] == len(wide)
    pairs = step.model_agreement(prepared)
    pair = pairs[(pairs["questionnaire"] == "phq9") & (pairs["model_a"] == first_model)
                 & (pairs["model_b"] == config.RATER_MODELS[1])].iloc[0]
    assert pair["r"] == pytest.approx(np.corrcoef(wide[first_model], wide[config.RATER_MODELS[1]])[0, 1])
    assert len(pairs) == len(schema.QUESTIONNAIRES) * len(config.RATER_MODELS) * (len(config.RATER_MODELS) - 1) / 2


def test_ordinal_bins_keep_equal_scores_together():
    v = np.array([8.0] * 100 + list(range(9, 49)), float)
    bins = step.quantile_bins(v)
    assert len(set(bins[:100])) == 1 and len(set(bins)) <= step.ORDINAL_BINS


def test_age_bands_have_no_gaps():
    raw = pd.DataFrame({"age": [18, 29.5, 30, 44.9, 59.5, 60, 17], "gender": "Female", "race": "White",
                        "hispanic": "no", "education": "x", "department_type": "UHS"})
    labels = step.group_labels(step.Study(None, None, raw, raw, None))["age band"]
    assert labels.tolist()[:6] == ["18-29", "18-29", "30-44", "30-44", "45-59", "60+"] and pd.isna(labels.iloc[6])


def test_tobit_blank_when_a_fit_fails_and_only_in_the_analysis_sample(study, monkeypatch):
    _, _, sample, tables = study
    prepared = step.prepare(sample, tables)
    monkeypatch.setattr(step, "psr", lambda v, Z: np.zeros(len(v)))
    fits = iter([(-90.0, None, type("F", (), {"success": True, "message": ""})()),     # null fit better: LR < 0
                 (-100.0, np.zeros(3), type("F", (), {"success": True, "message": ""})())] * 10)
    monkeypatch.setattr(step, "tobit", lambda y, X, floor: next(fits))
    floor = step.pansi_floor(prepared)
    pansi = floor[floor["questionnaire"] == "pansi_neg"]
    assert pansi["tobit_p"].isna().all() and (pansi.loc[pansi["sample"] == "analysis", "tobit_converged"] == 0).all()
    assert pansi.loc[pansi["sample"] != "analysis", "tobit_converged"].isna().all()
    assert step.converged(type("F", (), {"success": False, "message": "Desired error ... precision loss."})())
    assert not step.converged(type("F", (), {"success": False, "message": "Maximum iterations exceeded"})())


def test_a_questionnaire_without_baseline_values_gives_blanks(study):
    _, _, sample, tables = study
    prepared = step.prepare(sample, tables)
    prepared.people = prepared.people.drop(columns="pcl5_total_baseline")
    labels = step.group_labels(prepared)["gender"]
    rows = pd.DataFrame(step.by_group(prepared, "gender", labels))
    assert rows.loc[(rows["questionnaire"] == "pcl5") & (rows["result"] == "agreement"), "r"].isna().all()
    casemix = step.casemix(prepared, labels, "all")
    assert casemix.loc[casemix["measure"] == "pcl5 baseline, mean", "n"].eq(0).all()


def test_figures_skip_what_cannot_be_drawn(tmp_path):
    import style
    style.apply()
    floor = pd.DataFrame([dict(sample="analysis", questionnaire=q, wave=w, n=20, r=0.2, lo=0.0, hi=0.4, p=0.1,
                               ordinal_spearman=0.2, tobit_p=np.nan, n_no_ideation=np.nan)
                          for q in figures.QUESTIONNAIRES for w in figures.WAVES])
    figures.floor(floor, tmp_path)                                        # no Tobit or split rows: empty tables
    assert (tmp_path / "supplement_floor.png").exists()
    rows = [dict(moderator="m", level=lv, result="prediction", questionnaire=q, wave=w, n=5, r=np.nan, lo=np.nan,
                 hi=np.nan, p=np.nan) for lv in ("a", "b") for q in figures.QUESTIONNAIRES for w in figures.WAVES]
    figures.forest(pd.DataFrame(rows), "m", str, [], tmp_path, "empty")
    assert not (tmp_path / "empty.png").exists()
    many = pd.DataFrame([dict(r, level=f"g{k}", r=0.3, lo=0.1, hi=0.5) for k in range(6) for r in rows[:1]])
    with pytest.raises(ValueError, match="6 groups"):
        figures.forest(many, "m", str, [], tmp_path, "many")


def test_visit_casemix_headers_fit_every_service(tmp_path):
    groups = [("visit format", g) for g in ("all", "Video", "In person")]
    groups += [("service", g) for g in figures.SERVICE_ORDER]
    table = pd.DataFrame([dict(moderator=m, group=g, measure="participants", value=100, sd=np.nan) for m, g in groups])
    figures.style.apply()
    figures.visit_casemix(table, tmp_path)
    assert (tmp_path / "supplement_visit_casemix.png").stat().st_size > 0


def test_casemix_values_round_once_half_up():
    assert figures.value("female, share", 0.025, None) == "3"
    assert figures.value("note words, median", 1620.5, None) == "1,621"
    assert figures.value("age, mean", 35.15, 14.85) == "35.2 (14.9)"
    assert figures.value("age, mean", 30.0, np.nan) == "30.0 (–)"
