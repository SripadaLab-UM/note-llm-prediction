# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 05: participant characteristics (the full table; the paper's Table 1 and Results use a subset) and timing.

    python 05_table1.py <input folder> <step 01 output folder> <output folder>

Writes to the output folder:
    table1.csv  sample, characteristic, category, n, pct (of the sample), mean, sd, median, q1, q3
    timing.csv  sample, interval, n, median, q1, q3 (days); counts of the order of surveys and note
"""
import argparse
import importlib
from pathlib import Path

import pandas as pd

import config
from inputs import read_inputs
from scores import demographic_codes, llm_scores

prediction_covariates = importlib.import_module("07_prediction").covariates
SAMPLES = {"analysis": "analysis", "week 6 prediction sample": "model_week6",
           "week 18 prediction sample": "model_week18", "all index notes": "eligible"}
# flag column: sample.csv's, or prediction_samples() for the two prediction samples
CATEGORIES = {"Gender": "gender", "Race": "race", "Hispanic ethnicity": "hispanic", "Education": "education",
              "Department type": "department_type"}
SCORES = {"PHQ-9": "phq9_total", "GAD-7": "gad7_total", "PCL-5": "pcl5_total", "PANSI negative": "pansi_neg_total",
          "ISEL-12": "isel12_total", "RFQ": "rfq_total", "NEO neuroticism": "neo_total"}
MISSING = "Missing"
YES_NO = ["Yes", "No"]


def _pct(n: int, total: int) -> float:
    """Percent of the sample, unrounded; blank for an empty sample."""
    return 100 * n / total if total else float("nan")


def column(people: pd.DataFrame, name: str) -> pd.Series:
    """A column of the merged table; all blank if the data have no such measure."""
    return people[name] if name in people else pd.Series(float("nan"), index=people.index)


def continuous(name: str, values: pd.Series, total: int) -> dict:
    """n, % of the sample with a value, mean, SD, median and quartiles."""
    values = values.dropna().astype(float)
    return dict(characteristic=name, category="", n=len(values), pct=_pct(len(values), total),
                mean=values.mean(), sd=values.std(), median=values.median(),
                q1=values.quantile(0.25), q3=values.quantile(0.75))


def categorical(name: str, values: pd.Series, total: int, order: list[str] | None = None) -> list[dict]:
    """n and % per category, largest first (or in `order`), then blanks as 'Missing'."""
    values = values.astype("string")
    if (values == MISSING).any():
        raise ValueError(f"{name}: an answer is the text '{MISSING}', which this table uses for blanks")
    counts = values.value_counts()
    categories = order or sorted(counts.index, key=lambda c: (-counts[c], c))
    rows = [(c, int(counts.get(c, 0))) for c in categories]
    if values.isna().any():
        rows.append((MISSING, int(values.isna().sum())))
    return [dict(characteristic=name, category=c, n=n, pct=_pct(n, total)) for c, n in rows]


def yes_no(flag: pd.Series) -> pd.Series:
    """'Yes' / 'No' from a 0/1 or true/false column; blank stays blank."""
    return flag.astype("Float64").map({1.0: "Yes", 0.0: "No"})


def table1(people: pd.DataFrame) -> pd.DataFrame:
    """Table 1 rows for one sample."""
    total = len(people)
    rows = [dict(characteristic="Participants", category="", n=total, pct=100.0),
            continuous("Age, y", column(people, "age"), total)]
    for name, field in CATEGORIES.items():
        rows += categorical(name, people[field], total)
    rows += categorical("Note written with ambient AI scribe", yes_no(people["ambient"]), total, YES_NO)
    rows.append(continuous("Note length, words", people["words"], total))
    for name, measure in SCORES.items():
        rows.append(continuous(f"Baseline {name}", column(people, f"{measure}_baseline"), total))
    ideation = column(people, "pansi_neg_total_baseline")
    rows += categorical("Any suicidal ideation at baseline",
                        yes_no((ideation > config.IDEATION_THRESHOLD).where(ideation.notna())), total, YES_NO)
    for wave, label in (("week6", "week 6"), ("week18", "week 18")):      # month 12 not reported
        rows += categorical(f"Completed {label} survey after the note", yes_no(people[f"day_{wave}"].notna()), total,
                            YES_NO)
    return pd.DataFrame(rows)


def timing(people: pd.DataFrame) -> pd.DataFrame:
    """Days from the baseline survey to the note and from the note to each later survey: n, median, IQR."""
    intervals = {"baseline to note": people["note_day"] - people["day_baseline"],
                 "note to week 6": people["day_week6"] - people["note_day"],
                 "note to week 18": people["day_week18"] - people["note_day"]}
    rows = []
    for interval, days in intervals.items():
        days = days.dropna()
        rows.append(dict(interval=interval, n=len(days), median=days.median(),
                         q1=days.quantile(0.25), q3=days.quantile(0.75)))
    before = people["day_baseline"] < people["note_day"]
    in_order = before & (people["day_week6"] < people["day_week18"])      # later waves are on or after the note
    rows.append(dict(interval="baseline before the note", n=int(before.sum())))
    rows.append(dict(interval="baseline, note, week 6, week 18 in order", n=int(in_order.fillna(False).sum())))
    return pd.DataFrame(rows)


def note_scores(llm_items: pd.DataFrame, llm_global: pd.DataFrame) -> pd.DataFrame:
    """Each note's PHQ-9 LLM score at the primary version: the predictor in step 07's PHQ-9 models."""
    llm = llm_scores(llm_items, llm_global)
    llm = llm[(llm["version"] == config.PRIMARY_VERSION) & (llm["questionnaire"] == "phq9")]
    return llm[["person", "visit", "item_sum"]].rename(columns={"item_sum": "llm_phq9"})


def prediction_samples(people: pd.DataFrame) -> pd.DataFrame:
    """Who is in step 07's main PHQ-9 prediction model at week 6 and at week 18: analysis-sample participants with
    the note's LLM score, that week's PHQ-9 score and every covariate step 07 adjusts for. (At the time of writing,
    the GAD-7 and PANSI negative models have the same people; the PCL-5 models have fewer.)"""
    demographics = demographic_codes(people)                        # age, gender, race, ... coded as in step 07
    values = people.drop(columns=demographics.columns, errors="ignore").join(demographics)
    covariates = prediction_covariates("phq9", "+ demographics")    # baseline scales, traits and demographics
    in_analysis = people["analysis"].fillna(False).astype(bool)
    out = pd.DataFrame(index=people.index)
    for wave in config.OUTCOME_WAVES:                                # week6, week18
        needed = ["llm_phq9", f"phq9_total_{wave}"] + covariates
        has_all = values.reindex(columns=needed).notna().all(axis=1)
        out[f"model_{wave}"] = in_analysis & has_all
    return out


def build(sample: pd.DataFrame, participants: pd.DataFrame,
          scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 1 and timing for each sample. `scores`: note_scores()."""
    people = sample.merge(participants, on="person", how="left", validate="one_to_one", indicator=True)
    absent = int((people.pop("_merge") == "left_only").sum())
    if absent:
        raise ValueError(f"{absent} participants in sample.csv are not in participants.csv")
    people = people.merge(scores, on=["person", "visit"], how="left", validate="one_to_one")   # the index note
    people = people.join(prediction_samples(people))
    tables, times = [], []
    for name, flag in SAMPLES.items():
        chosen = people[people[flag]]
        tables.append(table1(chosen).assign(sample=name))
        times.append(timing(chosen).assign(sample=name))
    first = lambda frame: frame[["sample", *[c for c in frame if c != "sample"]]]
    return first(pd.concat(tables, ignore_index=True)), first(pd.concat(times, ignore_index=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("outputs", type=Path)
    a = ap.parse_args()
    tables = read_inputs(a.inputs, ["participants", "llm_items", "llm_global"])
    participants = tables["participants"]
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    scores = note_scores(tables["llm_items"], tables["llm_global"])
    table, times = build(sample, participants.drop(columns="index_day"), scores)
    a.outputs.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.outputs / "table1.csv", index=False)
    times.to_csv(a.outputs / "timing.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
