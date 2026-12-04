# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 07: does the language-model score predict later self-report beyond baseline (Figure 1)?

    python 07_prediction.py <input folder> <step 01 output folder> <output folder>

Analysis sample, and its subgroup whose baseline survey came on or before the note. For each questionnaire and
config.OUTCOME_WAVES, the five-model item sum at config.PRIMARY_VERSION against the later self-report, controlling
four nested covariate sets: the questionnaire's own baseline; + config.SYMPTOMS; + config.TRAITS;
+ config.DEMOGRAPHICS. All four on one set of rows, complete for every column of the last. Partial r with p and
95% CI by Fisher z; R^2 of the covariates without and with the score.

Writes to the output folder:
    prediction.csv  sample, questionnaire, wave, covariates, n, r, lo, hi, p, r2_without, r2_with, delta_r2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
import schema
import stats
from inputs import read_inputs
from scores import demographic_codes, llm_scores

SAMPLES = {"analysis": None, "baseline on or before the note": "baseline_first"}
STEPS = {"own baseline": [], "+ symptoms": config.SYMPTOMS, "+ traits": config.SYMPTOMS + config.TRAITS,
         "+ demographics": config.SYMPTOMS + config.TRAITS + config.DEMOGRAPHICS}


def baseline(name: str) -> str:
    """Column of a baseline measure in sample.csv; demographic codes keep their name."""
    return name if name in config.DEMOGRAPHICS else f"{name}_baseline"


def covariates(questionnaire: str, step: str) -> list[str]:
    """The questionnaire's own baseline, then the step's covariates, each once."""
    own = config.OWN_BASELINE[questionnaire]
    return list(dict.fromkeys(baseline(name) for name in [own, *STEPS[step]]))


def fit(frame: pd.DataFrame, columns: list[str]) -> dict:
    """Partial r of score and outcome given the columns, and the R^2 change; blank if too few rows."""
    Z = frame[columns].to_numpy(float)
    k = np.linalg.matrix_rank(np.column_stack([np.ones(len(frame)), Z])) - 1 if len(frame) else 0
    if len(frame) <= 3 + k:
        return dict(n=len(frame), r=np.nan, lo=np.nan, hi=np.nan, p=np.nan, r2_without=np.nan, r2_with=np.nan,
                    delta_r2=np.nan)
    y, x = frame["outcome"].to_numpy(float), frame["score"].to_numpy(float)
    result = stats.partial_r(y, x, Z)
    return {**{name: result[name] for name in ("n", "r", "lo", "hi", "p")}, **stats.delta_r2(y, x, Z)}


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per sample, questionnaire, wave and covariate set."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    people["baseline_first"] = people["day_baseline"] <= people["note_day"]
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    llm = llm[llm["version"] == config.PRIMARY_VERSION]
    llm = llm.merge(people[["visit"]].reset_index(), on=["person", "visit"])    # the index note only
    rows = []
    for sample_name, flag in SAMPLES.items():
        chosen = people if flag is None else people[people[flag].fillna(False).astype(bool)]
        for questionnaire in schema.QUESTIONNAIRES:
            score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"]
            for wave in config.OUTCOME_WAVES:
                outcome = f"{config.OWN_BASELINE[questionnaire]}_{wave}"
                frame = chosen.assign(score=score.reindex(chosen.index),
                                      outcome=chosen[outcome] if outcome in chosen else np.nan)
                last = covariates(questionnaire, "+ demographics")
                frame = frame.reindex(columns=["score", "outcome", *last])     # an absent measure: all blank
                frame = frame.astype(float).dropna()                             # one sample for every step
                for step in STEPS:
                    rows.append(dict(sample=sample_name, questionnaire=questionnaire, wave=wave, covariates=step,
                                     **fit(frame, covariates(questionnaire, step))))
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
    result = build(sample, tables)
    a.outputs.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.outputs / "prediction.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
