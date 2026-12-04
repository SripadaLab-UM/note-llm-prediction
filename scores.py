# SPDX-License-Identifier: GPL-3.0-or-later
"""Language-model questionnaire scores and demographic covariates, used by steps 06-09."""
import pandas as pd

import config
import schema

KEY = ["person", "visit", "version", "questionnaire"]
# Education answers by text match; bachelor's degree is the reference.
EDUCATION = {"edu_less_hs": "less than a high school", "edu_hs": "high school graduate",
             "edu_some_college": "some college", "edu_trade": "trade", "edu_associate": "associate",
             "edu_master": "master", "edu_doctorate": "doctorate"}


def item_sums(items: pd.DataFrame) -> pd.DataFrame:
    """Each model's questionnaire score: the sum of its item values, only if it answered every item."""
    needed = items["questionnaire"].map(lambda q: len(schema.ITEMS[q]))
    grouped = items.assign(needed=needed).groupby([*KEY, "model"])
    sums = grouped.agg(score=("value", "sum"), answered=("value", "count"), needed=("needed", "first"))
    return sums["score"].where(sums["answered"] == sums["needed"]).reset_index()


def llm_scores(items: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Per visit, note version and questionnaire: `item_sum`, the mean of the config.RATER_MODELS scores (missing
    unless every model has one), and `global`, the config.GLOBAL_MODEL overall rating."""
    sums = item_sums(items[items["model"].isin(config.RATER_MODELS)])
    wide = sums.set_index([*KEY, "model"])["score"].unstack("model").reindex(columns=config.RATER_MODELS)
    out = wide.mean(axis=1).where(wide.notna().all(axis=1)).rename("item_sum").to_frame()
    rated = ratings[ratings["model"] == config.GLOBAL_MODEL].set_index(KEY)["value"].rename("global")
    return out.join(rated, how="outer").reset_index()


def demographic_codes(people: pd.DataFrame) -> pd.DataFrame:
    """config.DEMOGRAPHICS from participants.csv answers and the visit's department type. Blank or 'prefer not'
    answers stay missing."""
    def answer(name, upper=False):
        values = people[name].astype("string").str.strip()
        return values.str.upper() if upper else values.str.lower()

    def coded(flag, known):
        return flag.astype(float).where(known.fillna(False).astype(bool))

    out = pd.DataFrame(index=people.index)
    out["age"] = pd.to_numeric(people["age"], errors="coerce")
    gender = answer("gender")
    known = gender.notna() & ~gender.str.contains("prefer", na=False)
    out["female"] = coded(gender == "female", known)
    out["gender_other"] = coded(~gender.isin(["female", "male"]), known)
    race = answer("race")
    known = race.notna() & ~race.str.contains("prefer", na=False)
    black = race.str.contains("black", na=False)
    out["race_asian"] = coded(race == "asian", known)
    out["race_black"] = coded(black, known)
    out["race_other"] = coded(~(race.isin(["white", "asian"]) | black), known)
    out["hispanic"] = answer("hispanic").map({"yes": 1.0, "no": 0.0}).astype(float)
    education = answer("education")
    known = education.notna() & ~education.str.contains("prefer", na=False)
    for name, text in EDUCATION.items():
        out[name] = coded(education.str.contains(text, regex=False, na=False), known)
    department = answer("department_type", upper=True)
    known = department.notna() & (department != "")
    out["dept_uhs"] = coded(department.str.contains("UHS", na=False), known)
    out["dept_other"] = coded(~department.str.contains("UHS|RUB", na=False), known)
    return out[config.DEMOGRAPHICS]
