# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 09: do the results hold for notes written with ambient AI documentation?

    python 09_ambient.py <input folder> <step 01 output folder> <output folder>

Analysis sample with a known note type. For each questionnaire, the five-model item sum at config.PRIMARY_VERSION,
separately in ambient AI and traditional notes: partial r with the baseline self-report given config.DEMOGRAPHICS,
and with the self-report at each of config.OUTCOME_WAVES given the own baseline + config.DEMOGRAPHICS. Interaction:
OLS of the later self-report on the score, note type and score x note type, given the own baseline +
config.DEMOGRAPHICS; self-report and score as z-scores. Each wave on one set of rows.

Writes to the output folder:
    ambient.csv              questionnaire, wave (baseline, week6, week18), note_type, n, r, lo, hi, p
    ambient_interaction.csv  questionnaire, wave, n, n_ambient, coef (score x ambient), lo, hi, p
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

NOTE_TYPES = {"ambient AI": 1.0, "traditional": 0.0}


def z(values: pd.Series) -> np.ndarray:
    """z-scores."""
    values = values.to_numpy(float)
    return (values - values.mean()) / values.std(ddof=1)


def partial(frame: pd.DataFrame, outcome: str, covariates: list[str]) -> dict:
    """stats.partial_r of score and outcome given the covariates."""
    result = stats.partial_r(frame[outcome].to_numpy(float), frame["score"].to_numpy(float),
                             frame[covariates].to_numpy(float))
    return {name: result[name] for name in ("n", "r", "lo", "hi", "p")}


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows by note type, and the interaction rows."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    people = people[people["ambient"].notna()]
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    llm = llm[llm["version"] == config.PRIMARY_VERSION]
    llm = llm.merge(people[["visit"]].reset_index(), on=["person", "visit"])    # the index note only
    by_type, interactions = [], []
    for questionnaire in schema.QUESTIONNAIRES:
        own = f"{config.OWN_BASELINE[questionnaire]}_baseline"
        score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"]
        frame = people.assign(score=score.reindex(people.index))
        for wave in ["baseline", *config.OUTCOME_WAVES]:
            outcome = f"{config.OWN_BASELINE[questionnaire]}_{wave}"
            covariates = config.DEMOGRAPHICS if wave == "baseline" else [own, *config.DEMOGRAPHICS]
            rows = frame.reindex(columns=["score", outcome, "ambient", *covariates]).astype(float).dropna()
            for note_type, flag in NOTE_TYPES.items():
                by_type.append(dict(questionnaire=questionnaire, wave=wave, note_type=note_type,
                                    **partial(rows[rows["ambient"] == flag], outcome, covariates)))
            if wave == "baseline":
                continue
            Z = np.column_stack([z(rows[own]), rows[config.DEMOGRAPHICS].to_numpy(float)])
            result = stats.interaction(z(rows[outcome]), z(rows["score"]), rows["ambient"].to_numpy(float), Z)
            interactions.append(dict(questionnaire=questionnaire, wave=wave, n=len(rows),
                                     n_ambient=int(rows["ambient"].sum()),
                                     **{k: result[k] for k in ("coef", "lo", "hi", "p")}))
    return pd.DataFrame(by_type), pd.DataFrame(interactions)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("outputs", type=Path)
    a = ap.parse_args()
    tables = read_inputs(a.inputs, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    by_type, interactions = build(sample, tables)
    a.outputs.mkdir(parents=True, exist_ok=True)
    by_type.to_csv(a.outputs / "ambient.csv", index=False)
    interactions.to_csv(a.outputs / "ambient_interaction.csv", index=False)
    print(by_type.round(3).to_string(index=False))
    print(interactions.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
