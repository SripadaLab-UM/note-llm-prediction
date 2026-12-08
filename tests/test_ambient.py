# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 09 and stats.interaction."""

import importlib

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy.stats import zscore

import config
import schema
import stats

step = importlib.import_module("09_ambient")
first = importlib.import_module("01_build_sample")


def test_interaction_matches_the_formula_fit():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(dict(x=rng.normal(size=120), g=rng.integers(0, 2, 120), c=rng.normal(size=120)))
    frame["y"] = frame["x"] + 0.5 * frame["x"] * frame["g"] + frame["c"] + rng.normal(size=120)
    fit = smf.ols("y ~ c + x * g", data=frame).fit()
    result = stats.interaction(frame["y"], frame["x"], frame["g"], frame[["c"]])
    assert result["coef"] == pytest.approx(fit.params["x:g"]) and result["p"] == pytest.approx(fit.pvalues["x:g"])
    assert [result["lo"], result["hi"]] == pytest.approx(list(fit.conf_int().loc["x:g"]))


def test_interaction_with_one_group_is_blank():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=50), rng.normal(size=50)
    assert np.isnan(stats.interaction(y, x, np.ones(50))["coef"])
    assert np.isnan(stats.interaction(y[:3], x[:3], np.array([0.0, 1.0, 1.0]))["coef"])


def test_constant_or_missing_values_give_blanks_not_errors():
    rng = np.random.default_rng(2)
    y, group = rng.normal(size=40), np.arange(40) % 2
    assert np.isnan(stats.interaction(y, np.zeros(40), group)["coef"])              # a score that does not vary
    assert np.isnan(stats.interaction(np.r_[y[:-1], np.nan], rng.normal(size=40), group)["coef"])


@pytest.fixture(scope="module")
def larger_folder(tmp_path_factory):
    """150 made-up people: enough rows for the interaction model with all demographic codes."""
    import make_synthetic
    folder = tmp_path_factory.mktemp("larger")
    for name, table in make_synthetic.make(people=150, seed=0).items():
        table[list(schema.TABLES[name]["columns"])].to_csv(folder / f"{name}.csv", index=False)
    return folder


@pytest.fixture
def inputs(larger_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(larger_folder), str(tmp_path / "01")])
    first.main()
    sample = pd.read_csv(tmp_path / "01" / "sample.csv", dtype={"person": str, "visit": str},
                         keep_default_na=False, na_values=[""])
    sample = sample.assign(ambient=[float(i % 2) for i in range(len(sample))])     # both note types
    return sample, step.read_inputs(larger_folder, ["participants", "llm_items", "llm_global"])


def _rows(sample, tables, questionnaire, columns):
    """The complete rows step 09 uses, built by hand."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person").set_index("person")
    codes = step.demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    scores = step.llm_scores(tables["llm_items"], tables["llm_global"])
    scores = scores[(scores["version"] == config.PRIMARY_VERSION) & (scores["questionnaire"] == questionnaire)]
    score = scores.merge(people[["visit"]].reset_index(), on=["person", "visit"]).set_index("person")["item_sum"]
    return people.assign(score=score.reindex(people.index))[["score", *columns]].astype(float).dropna()


def test_runs_on_the_synthetic_folder(synthetic_folder, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["01_build_sample.py", str(synthetic_folder), str(tmp_path / "01")])
    first.main()
    monkeypatch.setattr("sys.argv", ["09_ambient.py", str(synthetic_folder), str(tmp_path / "01"),
                                     str(tmp_path / "09")])
    step.main()
    agreement = pd.read_csv(tmp_path / "09" / "ambient_agreement.csv")
    interactions = pd.read_csv(tmp_path / "09" / "ambient_interaction.csv")
    assert len(agreement) == len(schema.QUESTIONNAIRES) * len(step.NOTE_TYPES)
    assert len(interactions) == len(schema.QUESTIONNAIRES) * len(config.OUTCOME_WAVES)
    difference = pd.read_csv(tmp_path / "09" / "ambient_difference.csv")
    assert len(difference) == len(schema.QUESTIONNAIRES) * (1 + len(config.OUTCOME_WAVES)) * 3


def test_agreement_is_the_partial_r_in_each_note_type(inputs):
    sample, tables = inputs
    agreement, _ = step.build(sample, tables)
    rows = _rows(sample, tables, "phq9", ["phq9_total_baseline", "ambient", *config.DEMOGRAPHICS])
    for note_type, flag in step.NOTE_TYPES.items():
        chosen = rows[rows["ambient"] == flag]
        expected = stats.partial_r(chosen["phq9_total_baseline"].to_numpy(), chosen["score"].to_numpy(),
                                   chosen[config.DEMOGRAPHICS].to_numpy())
        row = agreement[(agreement["questionnaire"] == "phq9") & (agreement["note_type"] == note_type)].iloc[0]
        assert row["n"] == expected["n"] > 0 and np.isclose(row["r"], expected["r"], equal_nan=True)


def test_interaction_is_the_ols_term_on_z_scores(inputs):
    sample, tables = inputs
    _, interactions = step.build(sample, tables)
    later = "phq9_total_week6"
    own, *others = step.prediction_covariates("phq9", "+ demographics")     # step 07's full set
    rows = _rows(sample, tables, "phq9", [later, "ambient", own, *others]).reset_index(drop=True)
    frame = rows[others].assign(y=zscore(rows[later], ddof=1), x=zscore(rows["score"], ddof=1),
                                base=zscore(rows[own], ddof=1), g=rows["ambient"])
    fit = smf.ols("y ~ base + " + " + ".join(others) + " + x * g", data=frame).fit()
    row = interactions[(interactions["questionnaire"] == "phq9") & (interactions["wave"] == "week6")].iloc[0]
    assert row["n"] == len(rows) and row["n_ambient"] == rows["ambient"].sum()
    assert row["coef"] == pytest.approx(fit.params["x:g"]) and row["p"] == pytest.approx(fit.pvalues["x:g"])


def test_constant_baseline_gives_blanks(inputs):
    sample, tables = inputs
    _, interactions = step.build(sample.assign(phq9_total_baseline=5.0), tables)
    assert interactions.loc[interactions["questionnaire"] == "phq9", "coef"].isna().all()


def test_difference_rows_are_the_partial_r_in_each_note_type(inputs, monkeypatch):
    sample, tables = inputs
    table = step.differences(sample, tables)
    covariates = step.prediction_covariates("phq9", "+ demographics")
    rows = _rows(sample, tables, "phq9", ["phq9_total_week6", "ambient", *covariates])
    cell = table[(table["questionnaire"] == "phq9") & (table["result"] == "week6")].set_index("note_type")
    for note_type, flag in step.NOTE_TYPES.items():
        chosen = rows[rows["ambient"] == flag]
        expected = stats.partial_r(chosen["phq9_total_week6"].to_numpy(), chosen["score"].to_numpy(),
                                   chosen[covariates].to_numpy())
        assert cell.loc[note_type, "n"] == expected["n"] > 0 and np.isclose(cell.loc[note_type, "r"], expected["r"])
    assert np.isclose(cell.loc["difference", "r"], cell.loc["ambient AI", "r"] - cell.loc["traditional", "r"])
    assert 0 < cell.loc["difference", "p"] <= 1
    assert cell.loc["difference", "lo"] < cell.loc["difference", "r"] < cell.loc["difference", "hi"]


def test_fisher_difference_by_hand():
    a = dict(n=80, r=0.6, **dict(zip(("lo", "hi"), stats.fisher_ci(0.6, 80, 5))))
    b = dict(n=300, r=0.3, **dict(zip(("lo", "hi"), stats.fisher_ci(0.3, 300, 5))))
    result = step.fisher_difference(a, b, 5, 5)
    z = (np.arctanh(0.6) - np.arctanh(0.3)) / np.sqrt(1 / 72 + 1 / 292)
    assert result["p"] == pytest.approx(2 * (1 - __import__("scipy").stats.norm.cdf(z)))
    assert result["lo"] < 0.3 < result["hi"] and result["hi"] - 0.3 < 0.3 - result["lo"]      # Zou: asymmetric
    assert np.isnan(step.fisher_difference(dict(a, r=np.nan), b, 5, 5)["p"])


def test_difference_found_when_only_one_note_type_agrees(monkeypatch):
    rng = np.random.default_rng(4)
    n = 200
    ambient = (np.arange(n) % 2).astype(float)
    score = rng.normal(size=n)
    own = np.where(ambient == 1, score, 0) + rng.normal(size=n) * np.where(ambient == 1, 0.3, 1)
    people = pd.DataFrame({"ambient": ambient, "phq9_total_baseline": own, "age": rng.normal(size=n),
                           "phq9_total_week6": own, "phq9_total_week18": own}, index=[f"p{i}" for i in range(n)])
    llm = pd.DataFrame({"person": people.index, "questionnaire": "phq9", "item_sum": score})
    monkeypatch.setattr(step, "prepare", lambda sample, tables: (people, llm))
    monkeypatch.setattr(step.schema, "QUESTIONNAIRES", ["phq9"])
    monkeypatch.setattr(config, "DEMOGRAPHICS", ["age"])
    monkeypatch.setattr(step, "prediction_covariates", lambda q, s: ["age"])
    row = step.differences(None, None).set_index(["result", "note_type"]).loc[("agreement", "difference")]
    assert row["r"] > 0.5 and row["lo"] > 0 and row["p"] < 0.01
