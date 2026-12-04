# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 08: does the language-model score improve prediction of later suicidal ideation (Figure 4)?

    python 08_suicidal_ideation.py <input folder> <step 01 output folder> <output folder>

Analysis sample. Outcome: any ideation (PANSI negative total above config.IDEATION_THRESHOLD) at each of
config.OUTCOME_WAVES. Groups: everyone, predicted from baseline PANSI negative + config.DEMOGRAPHICS; and those
without ideation at baseline (new onset), from config.DEMOGRAPHICS. Each with and without the five-model PANSI
negative item sum at config.PRIMARY_VERSION, on one set of rows. Cross-validated AUC gain with bootstrap 95% CI and p
(stats.auc_gain) for three models: L2 with C chosen by inner cross-validation (the main result), C = 1 and
unpenalized; likelihood-ratio test of the score in the unpenalized model. A cell with fewer than config.CV_FOLDS
events or non-events is left blank. Hours of computing per cell: set config.JOBS to use more cores.

Writes to the output folder:
    ideation.csv  group, wave, model, n, events, auc_without, auc_with, gain, lo, hi, p, lrt_statistic, lrt_df,
                  lrt_p, c_without, c_with (the C chosen on all rows; cross-validated model only)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
import stats
from inputs import read_inputs
from scores import demographic_codes, llm_scores

BASELINE = "pansi_neg_total_baseline"
GROUPS = {"all": [BASELINE, *config.DEMOGRAPHICS], "no ideation at baseline": config.DEMOGRAPHICS}
MODELS = {"cross-validated C": "cv", "C = 1": 1.0, "unpenalized": None}


def cells(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]):
    """(group, wave, X without the score, X with it, outcome 0/1) for each group and wave."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    llm = llm[(llm["version"] == config.PRIMARY_VERSION) & (llm["questionnaire"] == "pansi_neg")]
    score = llm.merge(people[["visit"]].reset_index(), on=["person", "visit"]).set_index("person")["item_sum"]
    for wave in config.OUTCOME_WAVES:
        outcome = f"pansi_neg_total_{wave}"
        frame = people.assign(score=score.reindex(people.index),
                              outcome=people[outcome] if outcome in people else np.nan)
        frame = frame.reindex(columns=["score", "outcome", *GROUPS["all"]]).astype(float).dropna()
        for group, columns in GROUPS.items():
            rows = frame if group == "all" else frame[frame[BASELINE] <= config.IDEATION_THRESHOLD]
            y = (rows["outcome"] > config.IDEATION_THRESHOLD).to_numpy(int)
            yield group, wave, rows[columns].to_numpy(float), rows[[*columns, "score"]].to_numpy(float), y


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per group, wave and model."""
    rows = []
    for group, wave, X0, X1, y in cells(sample, tables):
        size = dict(group=group, wave=wave, n=len(y), events=int(y.sum()))
        if min(y.sum(), len(y) - y.sum()) < config.CV_FOLDS:
            rows += [dict(size, model=model) for model in MODELS]
            continue
        test = stats.lrt(X0, X1, y)
        test = dict(lrt_statistic=test["statistic"], lrt_df=test["df"], lrt_p=test["p"])
        for model, penalty in MODELS.items():
            gain = stats.auc_gain(X0, X1, y, penalty)
            chosen = (dict(c_without=stats.chosen_c(X0, y), c_with=stats.chosen_c(X1, y)) if penalty == "cv"
                      else {})
            rows.append(dict(size, model=model, **{k: v for k, v in gain.items() if k not in size}, **test,
                             **chosen))
    columns = ["group", "wave", "model", "n", "events", "auc_without", "auc_with", "gain", "lo", "hi", "p",
               "lrt_statistic", "lrt_df", "lrt_p", "c_without", "c_with"]
    return pd.DataFrame(rows).reindex(columns=columns)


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
    result.to_csv(a.outputs / "ideation.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
