# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 07: does the language-model score predict later self-report beyond baseline (Figure 1)?

    python 07_prediction.py <input folder> <step 01 output folder> <output folder>

Partial r with later self-report beyond baseline, overall and by weeks from the note to the survey (Figure 1B).

Writes to the output folder:
    prediction.csv  sample, questionnaire, wave, covariates, n, r, lo, hi, p, r2_without, r2_with, delta_r2
    horizon.csv     questionnaire, line (note or baseline survey), band, median_weeks, n, r, lo, hi, p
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

SAMPLES = {"analysis": None, "baseline before the note": "baseline_first"}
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
    """Partial r of score and outcome given the columns, and the R^2 change."""
    Z = frame[columns].to_numpy(float)
    y, x = frame["outcome"].to_numpy(float), frame["score"].to_numpy(float)
    result = stats.partial_r(y, x, Z)
    return {**{name: result[name] for name in ("n", "r", "lo", "hi", "p")}, **stats.delta_r2(y, x, Z)}


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per sample, questionnaire, wave and covariate set: partial r with later self-report under four nested
    covariate sets, also where the baseline survey came before the note."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    people["baseline_first"] = people["day_baseline"] < people["note_day"]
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


def horizon(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per questionnaire, line and band of config.HORIZON_BANDS. Every eligible note, week 6 and week 18 pooled;
    each partial r also given the other covariates, the wave and both time gaps (baseline survey to note, note to later
    survey); bands of days from the note or from the baseline survey to the later survey; a participant's earlier wave
    if both fall in one band."""
    people = sample[sample["eligible"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    llm = llm[llm["version"] == config.PRIMARY_VERSION].merge(people[["visit"]].reset_index(), on=["person", "visit"])
    rows = []
    for questionnaire in schema.QUESTIONNAIRES:
        score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"]
        last = covariates(questionnaire, "+ demographics")
        waves = []
        for k, wave in enumerate(config.OUTCOME_WAVES):
            outcome = f"{config.OWN_BASELINE[questionnaire]}_{wave}"
            waves.append(people.assign(score=score.reindex(people.index), wave=float(k),
                                       outcome=people[outcome] if outcome in people else np.nan,
                                       survey_day=people[f"day_{wave}"]))
        frame = pd.concat(waves).reset_index()
        frame["gap"] = (frame["note_day"] - frame["day_baseline"]) / 30            # months, baseline survey to note
        frame["to_survey"] = (frame["survey_day"] - frame["note_day"]) / 30         # months, note to later survey
        columns = ["person", "score", "outcome", "wave", "gap", "to_survey", "survey_day", "note_day",
                   "day_baseline", *last]
        frame = frame.reindex(columns=columns)
        frame[columns[1:]] = frame[columns[1:]].astype(float)
        frame = frame.dropna()
        for line, start, predictor, others in (("note", "note_day", "score", last),
                                               ("baseline survey", "day_baseline", last[0], [*last[1:], "score"])):
            days = frame["survey_day"] - frame[start]
            for band, (low, high) in config.HORIZON_BANDS.items():
                inside = (days >= low) & (days <= high if high is not None else True)
                chosen = frame[inside].sort_values("wave", kind="stable").drop_duplicates("person")
                result = stats.partial_r(chosen["outcome"].to_numpy(), chosen[predictor].to_numpy(),
                                         chosen[[*others, "wave", "gap", "to_survey"]].to_numpy())
                rows.append(dict(questionnaire=questionnaire, line=line, band=band,
                                 median_weeks=float(days[chosen.index].median() / 7) if len(chosen) else np.nan,
                                 **{name: result[name] for name in ("n", "r", "lo", "hi", "p")}))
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
    times = horizon(sample, tables)
    times.to_csv(a.outputs / "horizon.csv", index=False)
    print(times.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
