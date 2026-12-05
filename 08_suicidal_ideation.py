# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 08: does the language-model score improve prediction of later suicidal ideation (Figure 4)?

    python 08_suicidal_ideation.py <input folder> <step 01 output folder> <output folder>

Analysis sample. Outcome: any ideation (PANSI negative total above config.IDEATION_THRESHOLD) at each of
config.OUTCOME_WAVES. Groups: everyone, predicted from baseline PANSI negative + config.DEMOGRAPHICS; and those
without ideation at baseline (new onset), from config.DEMOGRAPHICS. Each with and without the rater-model PANSI
negative item sum at config.PRIMARY_VERSION, on one set of rows. Cross-validated AUC gain of L2 logistic regression
with C chosen by inner cross-validation, bootstrap 95% CI and p (stats.auc_gain); likelihood-ratio test of the score
in unpenalized logistic regression. A cell with too few events or non-events to leave config.INNER_FOLDS of each in
every training fold is left blank. Each cell takes hours: config.JOBS sets the number of cores.

Writes to the output folder, a row as each cell finishes:
    ideation.csv  group, wave, n, events, auc_without, auc_with, gain, lo, hi, p, redraws (bootstrap resamples drawn
                  again), lrt_statistic, lrt_df, lrt_p, c_without, c_with (the C chosen on all rows)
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
COLUMNS = ["group", "wave", "n", "events", "auc_without", "auc_with", "gain", "lo", "hi", "p", "redraws",
           "lrt_statistic", "lrt_df", "lrt_p", "c_without", "c_with"]


def fewest() -> int:
    """Fewest events (and non-events) that leave config.INNER_FOLDS of each in every outer training fold."""
    count = config.INNER_FOLDS
    while count - -(-count // config.CV_FOLDS) < config.INNER_FOLDS:
        count += 1
    return count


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
            chosen = frame if group == "all" else frame[frame[BASELINE] <= config.IDEATION_THRESHOLD]
            y = (chosen["outcome"] > config.IDEATION_THRESHOLD).to_numpy(int)
            yield group, wave, chosen[columns].to_numpy(float), chosen[[*columns, "score"]].to_numpy(float), y


def rows(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]):
    """One row per group and wave, as each is computed."""
    for group, wave, X0, X1, y in cells(sample, tables):
        row = dict(group=group, wave=wave, n=len(y), events=int(y.sum()))
        if min(y.sum(), len(y) - y.sum()) >= fewest():
            test = stats.lrt(X0, X1, y)
            row.update({k: v for k, v in stats.auc_gain(X0, X1, y).items() if k not in row},
                       lrt_statistic=test["statistic"], lrt_df=test["df"], lrt_p=test["p"],
                       c_without=stats.chosen_c(X0, y), c_with=stats.chosen_c(X1, y))
        yield row


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """All rows."""
    return pd.DataFrame(list(rows(sample, tables))).reindex(columns=COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("outputs", type=Path)
    a = ap.parse_args()
    tables = read_inputs(a.inputs, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    a.outputs.mkdir(parents=True, exist_ok=True)
    out = a.outputs / "ideation.csv"
    pd.DataFrame(columns=COLUMNS).to_csv(out, index=False)
    for row in rows(sample, tables):
        pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(out, mode="a", header=False, index=False)
        print(pd.Series(row).to_string(), flush=True)


if __name__ == "__main__":
    main()
