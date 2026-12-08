# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 09: do the results hold for notes written with ambient AI documentation?

    python 09_ambient.py <input folder> <step 01 output folder> <output folder>

Agreement within each note type, the score x note type interaction on later self-report, and the partial r within
each note type with the difference between them.

Writes to the output folder:
    ambient_agreement.csv    questionnaire, note_type, n, r, lo, hi, p
    ambient_interaction.csv  questionnaire, wave, n, n_ambient, coef (score x ambient), lo, hi, p
    ambient_difference.csv   questionnaire, result (agreement, week6, week18), note_type (ambient AI, traditional,
                             difference), n, r, lo, hi, p. Within a note type: partial r with Fisher 95% CI and p.
                             Difference: r ambient minus r traditional, Fisher z test p and Zou's (2007) 95% CI.
"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, zscore

import config
import schema
import stats
from inputs import read_inputs
from scores import demographic_codes, llm_scores

NOTE_TYPES = {"ambient AI": 1.0, "traditional": 0.0}
prediction_covariates = importlib.import_module("07_prediction").covariates


def partial(frame: pd.DataFrame, outcome: str, covariates: list[str]) -> dict:
    """stats.partial_r of score and outcome given the covariates."""
    result = stats.partial_r(frame[outcome].to_numpy(float), frame["score"].to_numpy(float),
                             frame[covariates].to_numpy(float))
    return {name: result[name] for name in ("n", "r", "lo", "hi", "p")}


def prepare(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analysis-sample people with a known note type and demographic codes, and their index note's scores."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    people = people[people["ambient"].notna()]
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    llm = llm[llm["version"] == config.PRIMARY_VERSION]
    llm = llm.merge(people[["visit"]].reset_index(), on=["person", "visit"])    # the index note only
    return people, llm


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agreement rows by note type, and the interaction rows."""
    people, llm = prepare(sample, tables)
    agreement, interactions = [], []
    for questionnaire in schema.QUESTIONNAIRES:
        own = f"{config.OWN_BASELINE[questionnaire]}_baseline"
        score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"]
        frame = people.assign(score=score.reindex(people.index))
        rows = frame.reindex(columns=["score", own, "ambient", *config.DEMOGRAPHICS]).astype(float).dropna()
        for note_type, flag in NOTE_TYPES.items():
            agreement.append(dict(questionnaire=questionnaire, note_type=note_type,
                                  **partial(rows[rows["ambient"] == flag], own, config.DEMOGRAPHICS)))
        covariates = prediction_covariates(questionnaire, "+ demographics")     # own baseline first
        for wave in config.OUTCOME_WAVES:
            outcome = f"{config.OWN_BASELINE[questionnaire]}_{wave}"
            rows = frame.reindex(columns=["score", outcome, "ambient", *covariates]).astype(float).dropna()
            Z = np.column_stack([zscore(rows[own], ddof=1), rows[covariates[1:]].to_numpy(float)])
            result = stats.interaction(zscore(rows[outcome], ddof=1), zscore(rows["score"], ddof=1),
                                       rows["ambient"].to_numpy(float), Z)
            interactions.append(dict(questionnaire=questionnaire, wave=wave, n=len(rows),
                                     n_ambient=int(rows["ambient"].sum()),
                                     **{k: result[k] for k in ("coef", "lo", "hi", "p")}))
    return pd.DataFrame(agreement), pd.DataFrame(interactions)


def fisher_difference(a: dict, b: dict, ka: int, kb: int) -> dict:
    """Difference of two independent partial r's (a minus b): Fisher z test p, and Zou's (2007) 95% CI from each
    r's Fisher CI. k: independent covariate columns behind each r."""
    r = a["r"] - b["r"]
    if not (np.isfinite(r) and np.isfinite([a["lo"], a["hi"], b["lo"], b["hi"]]).all()):
        return dict(r=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    se = np.sqrt(1 / (a["n"] - ka - 3) + 1 / (b["n"] - kb - 3))
    p = float(2 * norm.sf(abs(np.arctanh(a["r"]) - np.arctanh(b["r"])) / se))
    lo = r - np.sqrt((a["r"] - a["lo"]) ** 2 + (b["hi"] - b["r"]) ** 2)
    hi = r + np.sqrt((a["hi"] - a["r"]) ** 2 + (b["r"] - b["lo"]) ** 2)
    return dict(r=float(r), lo=float(lo), hi=float(hi), p=p)


def rank(Z: np.ndarray) -> int:
    """Independent covariate columns in a design with intercept."""
    return int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Z)), Z]))) - 1 if len(Z) else 0


def differences(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Partial r within each note type and their difference: agreement given DEMOGRAPHICS; later self-report given
    step 07's "+ demographics" covariates."""
    people, llm = prepare(sample, tables)
    rows = []
    for questionnaire in schema.QUESTIONNAIRES:
        own = f"{config.OWN_BASELINE[questionnaire]}_baseline"
        score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"]
        frame = people.assign(score=score.reindex(people.index))
        cells = [("agreement", own, list(config.DEMOGRAPHICS))]
        cells += [(wave, f"{config.OWN_BASELINE[questionnaire]}_{wave}", prediction_covariates(questionnaire,
                                                                                            "+ demographics"))
                  for wave in config.OUTCOME_WAVES]
        for result, outcome, covariates in cells:
            columns = list(dict.fromkeys(["score", outcome, "ambient", *covariates]))
            data = frame.reindex(columns=columns).astype(float).dropna()
            y, x, ambient = (data[c].to_numpy(float) for c in (outcome, "score", "ambient"))
            Z = data[[c for c in covariates if c != outcome]].to_numpy(float)
            within, k = {}, {}
            for note_type, flag in NOTE_TYPES.items():
                m = ambient == flag
                within[note_type], k[note_type] = stats.partial_r(y[m], x[m], Z[m]), rank(Z[m])
                rows.append(dict(questionnaire=questionnaire, result=result, note_type=note_type,
                                 **{key: within[note_type][key] for key in ("n", "r", "lo", "hi", "p")}))
            rows.append(dict(questionnaire=questionnaire, result=result, note_type="difference", n=len(y),
                             **fisher_difference(within["ambient AI"], within["traditional"], k["ambient AI"],
                                                 k["traditional"])))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("outputs", type=Path)
    a = ap.parse_args()
    tables = read_inputs(a.inputs, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    agreement, interactions = build(sample, tables)
    a.outputs.mkdir(parents=True, exist_ok=True)
    agreement.to_csv(a.outputs / "ambient_agreement.csv", index=False)
    interactions.to_csv(a.outputs / "ambient_interaction.csv", index=False)
    difference = differences(sample, tables)
    difference.to_csv(a.outputs / "ambient_difference.csv", index=False)
    print(agreement.round(3).to_string(index=False))
    print(interactions.round(3).to_string(index=False))
    print(difference.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
