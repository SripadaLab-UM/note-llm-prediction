# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 06: concurrent validity of the language-model scores against the baseline self-report (Figures 2 and 3).

    python 06_concurrent_validity.py <input folder> <step 01 output folder> <output folder>

Analysis sample. For each note version and questionnaire, the five-model item sum (and, at config.PRIMARY_VERSION,
the global rating) against the same questionnaire's baseline score: Pearson r on complete pairs, and the partial r
controlling config.DEMOGRAPHICS on rows complete for every covariate. 95% CIs by Fisher z. For Figure 2, up to ten
quantile bins of the baseline score at config.PRIMARY_VERSION (tied scores share a bin): mean baseline score, mean
item sum with 95% CI (mean +/- 1.96 SE), and the least-squares line of the item sum on the baseline score with what
its 95% confidence band needs (mean and sum of squares of the baseline score, residual SD).

Writes to the output folder:
    concurrent.csv       version, questionnaire, score, n, r, lo, hi, p, n_adjusted, r_adjusted, lo_adjusted,
                         hi_adjusted, p_adjusted
    concurrent_bins.csv  questionnaire, bin, n, self_report, llm, llm_lo, llm_hi, fit_intercept, fit_slope,
                         fit_x_mean, fit_x_ss, fit_residual_sd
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

SCORES = {"item_sum": "item sum", "global": "global rating"}
DECILES = 10
FIT = ["fit_intercept", "fit_slope", "fit_x_mean", "fit_x_ss", "fit_residual_sd"]


def column(people: pd.DataFrame, name: str) -> pd.Series:
    """A column of the merged table; all blank if the data have no such measure."""
    return people[name] if name in people else pd.Series(float("nan"), index=people.index)


def correlation(score: pd.Series, own: pd.Series, covariates: pd.DataFrame | None = None) -> dict:
    """stats.partial_r on the complete rows."""
    frame = pd.concat([score, own] + ([] if covariates is None else [covariates]), axis=1).dropna()
    result = stats.partial_r(frame.iloc[:, 1].to_numpy(float), frame.iloc[:, 0].to_numpy(float),
                             None if covariates is None else frame.iloc[:, 2:].to_numpy(float))
    return {name: result[name] for name in ("n", "r", "lo", "hi", "p")}


def prepare(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The analysis sample with participant details, and its index-note language-model scores."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    return people, llm.merge(people[["visit"]].reset_index(), on=["person", "visit"])    # the index note only


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per note version, questionnaire and score."""
    people, llm = prepare(sample, tables)
    covariates = demographic_codes(people)
    rows = []
    for version in schema.VERSIONS:
        for questionnaire in schema.QUESTIONNAIRES:
            chosen = llm[(llm["version"] == version) & (llm["questionnaire"] == questionnaire)].set_index("person")
            own = column(people, f"{config.OWN_BASELINE[questionnaire]}_baseline")
            for name, label in SCORES.items():
                if chosen.empty or (name == "global" and version != config.PRIMARY_VERSION):
                    continue
                score = chosen[name].reindex(people.index)
                plain = correlation(score, own)
                adjusted = correlation(score, own, covariates)
                rows.append(dict(version=version, questionnaire=questionnaire, score=label, **plain,
                                 **{f"{key}_adjusted": value for key, value in adjusted.items()}))
    return pd.DataFrame(rows)


def bins(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Up to DECILES bins of the baseline self-report per questionnaire at config.PRIMARY_VERSION, tied scores in one
    bin, with the least-squares line of the score on the self-report."""
    people, llm = prepare(sample, tables)
    llm = llm[llm["version"] == config.PRIMARY_VERSION]
    rows = []
    for questionnaire in schema.QUESTIONNAIRES:
        score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"].reindex(people.index)
        pairs = pd.DataFrame({"own": column(people, f"{config.OWN_BASELINE[questionnaire]}_baseline"),
                              "llm": score}).dropna()
        if len(pairs) < DECILES or pairs["own"].nunique() < 2:
            continue
        pairs["bin"] = pd.qcut(pairs["own"], DECILES, labels=False, duplicates="drop") + 1
        slope, intercept = np.polyfit(pairs["own"], pairs["llm"], 1)
        fit = dict(fit_intercept=intercept, fit_slope=slope, fit_x_mean=pairs["own"].mean(),
                   fit_x_ss=((pairs["own"] - pairs["own"].mean()) ** 2).sum(),
                   fit_residual_sd=np.sqrt(((pairs["llm"] - intercept - slope * pairs["own"]) ** 2).sum()
                                           / (len(pairs) - 2)))
        for number, group in pairs.groupby("bin"):
            half = 1.96 * group["llm"].std() / np.sqrt(len(group))
            rows.append(dict(questionnaire=questionnaire, bin=int(number), n=len(group),
                             self_report=group["own"].mean(), llm=group["llm"].mean(),
                             llm_lo=group["llm"].mean() - half, llm_hi=group["llm"].mean() + half,
                             **fit))
    return pd.DataFrame(rows, columns=["questionnaire", "bin", "n", "self_report", "llm", "llm_lo", "llm_hi",
                                       *FIT])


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
    result.to_csv(a.outputs / "concurrent.csv", index=False)
    bins(sample, tables).to_csv(a.outputs / "concurrent_bins.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
