# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 04: language-model answers to every questionnaire item, and one overall rating, for each rated note version
(prompts.py).

    python 04_score_notes.py <input folder> <step 01 outputs> <step 03 outputs> <output folder> [--call-model]

Every rater's answer to every item and one overall rating, checked against the prompts this code builds;
--call-model asks for missing ones.

Writes to the output folder:
    scoring.csv            per table and model: answers expected, stored, called, without a valid answer, and
                           stored rows left out
    llm_items_called.csv   with --call-model: its answers, in the llm_items.csv format, each saved as it arrives;
                           a rerun with --call-model into the same folder asks only what is still missing
    llm_global_called.csv  the same for llm_global.csv
    llm_items.csv          with --call-model: the stored answers and the new ones, in the input format; steps
    llm_global.csv         06-10 read these from the input folder, so copy them there before running those steps
"""
import argparse
from pathlib import Path

import pandas as pd

import config
import instruments
import llm
import prompts
import schema
from inputs import InputError, read_inputs

NOTE = ["person", "visit", "version"]


def expected(rated: pd.DataFrame, asked: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The item and overall-rating jobs for the rated notes, without models."""
    notes = rated[NOTE].drop_duplicates()
    items, overall = [], []
    for questionnaire in schema.QUESTIONNAIRES:
        these = notes[notes["person"].isin(asked)] if questionnaire == "pcl5" else notes
        overall.append(these[these["version"] == config.PRIMARY_VERSION].assign(questionnaire=questionnaire))
        items += [these.assign(questionnaire=questionnaire, item=item) for item in schema.ITEMS[questionnaire]]
    return pd.concat(items, ignore_index=True), pd.concat(overall, ignore_index=True)


def prompt_of(row, text: str) -> str:
    if "item" in row:
        return prompts.item_prompt(row["questionnaire"], int(row["item"]), text)
    return prompts.global_prompt(row["questionnaire"], text)


def valid(table: str, stored: pd.DataFrame) -> pd.Series:
    """Whether each stored answer is one the code accepts: an answer option with its value, or a total in range;
    blank answers count as valid."""
    if table == "items":
        values = {(q, label): float(v) for q, spec in instruments.QUESTIONNAIRES.items()
                  for v, label in spec["options"]}
        blank = stored["answer"].isna() & stored["value"].isna()
        right = [values.get((q, a)) == v
                 for q, a, v in zip(stored["questionnaire"], stored["answer"], stored["value"])]
        return blank | pd.Series(right, stored.index)
    bounds = stored["questionnaire"].map(prompts.global_range)
    whole = stored["value"].isna() | ((stored["value"] % 1 == 0)
                                      & (stored["value"] >= bounds.str[0]) & (stored["value"] <= bounds.str[1]))
    return whole


def check(table: str, jobs: pd.DataFrame, stored: pd.DataFrame, models: list[str], notes: pd.Series
          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every expected (job, model) with its stored row, whether the stored prompt and answer match, and the stored
    rows left out."""
    key = schema.TABLES[f"llm_{table}"]["key"]
    jobs = jobs.merge(pd.DataFrame({"model": models}), how="cross")
    rows = jobs.merge(stored, on=key, how="outer", indicator=True)
    left_out = rows[rows["_merge"] == "right_only"]
    rows = rows[rows["_merge"] != "right_only"].copy()
    rows["stored"] = rows["_merge"] == "both"
    hashes = {}
    sha = []
    for row in rows[jobs.columns.drop("model")].to_dict("records"):
        k = tuple(row.values())
        if k not in hashes:
            hashes[k] = llm.sha256(prompt_of(row, notes[(row["person"], row["visit"], row["version"])]))
        sha.append(hashes[k])
    rows["sha"] = sha
    rows["prompt_ok"] = ~rows["stored"] | (rows["prompt_sha256"] == rows["sha"])
    rows["answer_ok"] = ~rows["stored"] | valid(table, rows)
    return rows.drop(columns="_merge"), left_out


def call(table: str, missing: pd.DataFrame, notes: pd.Series, workers: int = 1, save: Path | None = None
         ) -> pd.DataFrame:
    """New answers for the missing rows, in the input format, asked with llm.ask_each: saved to
    save/llm_<table>_called.csv as they arrive; a call that fails is left out, so a later run asks again."""
    columns = list(schema.TABLES[f"llm_{table}"]["columns"])

    def answer(row: dict) -> dict:
        prompt = prompt_of(row, notes[(row["person"], row["visit"], row["version"])])
        if table == "items":
            labels = prompts.options(row["questionnaire"])
            chosen = llm.ask(row["model"], prompt, lambda text, labels=labels: llm.parse_choice(text, labels),
                             config.ANSWER_ATTEMPTS, config.RATE_EFFORT)
            values = {label: float(v) for v, label in instruments.QUESTIONNAIRES[row["questionnaire"]]["options"]}
            row |= {"answer": chosen, "value": values.get(chosen)}
        else:
            lo, hi = prompts.global_range(row["questionnaire"])
            number = llm.ask(row["model"], prompt, lambda text, lo=lo, hi=hi: llm.parse_number(text, lo, hi),
                             config.ANSWER_ATTEMPTS, config.RATE_EFFORT)
            row["value"] = None if number is None else float(number)
        return row | {"prompt_sha256": llm.sha256(prompt)}

    out = llm.ask_each(missing.to_dict("records"), answer, table, columns, workers,
                       None if save is None else save / f"llm_{table}_called.csv",
                       blank=lambda row: row["value"] is None)
    return pd.DataFrame(out, columns=columns)


def build(rated: pd.DataFrame, stored: dict[str, pd.DataFrame], asked: set, call_model: bool = False,
          workers: int = 1, save: Path | None = None) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The counts table and the answers of new calls ("items", "global"). Stops on a changed prompt, an answer the
    code would not accept, or a missing answer without call_model."""
    notes = rated.set_index(NOTE)["text"]
    item_jobs, global_jobs = expected(rated, asked)
    counts, called = [], {}
    for table, jobs, models in (("items", item_jobs, config.RATER_MODELS),
                                ("global", global_jobs, [config.GLOBAL_MODEL])):
        rows, left_out = check(table, jobs, stored[table], models, notes)
        name = f"llm_{table}.csv"
        if not rows["prompt_ok"].all():
            raise InputError(f"{name}: {(~rows['prompt_ok']).sum()} answers were given another prompt than this "
                             "code builds")
        if not rows["answer_ok"].all():
            raise InputError(f"{name}: {(~rows['answer_ok']).sum()} answers are not an answer option with its value "
                             "or a whole number in the questionnaire's range")
        missing = rows[~rows["stored"]]
        if len(missing) and not call_model:
            raise InputError(f"{name}: no answer for {len(missing)} prompts (--call-model asks the models)")
        called[table] = call(table, missing[schema.TABLES[name[:-4]]["key"]], notes, workers, save)
        for model in models:
            mine, new = rows[rows["model"] == model], called[table][called[table]["model"] == model]
            counts.append(dict(table=table, model=model, expected=len(mine), stored=int(mine["stored"].sum()),
                               called=len(new),
                               no_answer=int((mine["stored"] & mine["value"].isna()).sum() + new["value"].isna().sum()),
                               left_out=int((left_out["model"] == model).sum()), n=mine["person"].nunique()))
        counts.append(dict(table=table, model="other models", expected=0, stored=0, called=0, no_answer=0,
                           left_out=int((~left_out["model"].isin(models)).sum()),
                           n=left_out.loc[~left_out["model"].isin(models), "person"].nunique()))
    return pd.DataFrame(counts), called


def complete(table: str, stored: pd.DataFrame, called: pd.DataFrame) -> pd.DataFrame:
    """The stored rows and the new answers, one row per key, in the input table's columns and order."""
    spec = schema.TABLES[f"llm_{table}"]
    rows = pd.concat([stored, called], ignore_index=True).drop_duplicates(spec["key"], keep="last")
    return rows[list(spec["columns"])].sort_values(spec["key"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("step03", type=Path)
    ap.add_argument("outputs", type=Path)
    ap.add_argument("--call-model", action="store_true", help="ask the models for missing answers (paid)")
    ap.add_argument("--workers", type=int, default=1, help="prompts asked at a time with --call-model")
    a = ap.parse_args()
    tables = read_inputs(a.inputs, ["llm_items", "llm_global"])
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    asked = set(sample.loc[sample["pcl5_asked_baseline"] == 1, "person"])
    rated = pd.read_csv(a.step03 / "rated_notes.csv", dtype=str, keep_default_na=False)
    stored = {"items": tables["llm_items"], "global": tables["llm_global"]}
    a.outputs.mkdir(parents=True, exist_ok=True)
    if a.call_model:   # answers an earlier --call-model run saved here count as stored, so they are not asked again
        for table in stored:
            path = a.outputs / f"llm_{table}_called.csv"
            if path.exists():
                earlier = pd.read_csv(path, dtype={"person": str, "visit": str})
                stored[table] = pd.concat([stored[table], earlier], ignore_index=True).drop_duplicates(
                    schema.TABLES[f"llm_{table}"]["key"])
    counts, called = build(rated, stored, asked, a.call_model, a.workers, a.outputs if a.call_model else None)
    if a.call_model:
        for table in stored:
            complete(table, stored[table], called[table]).to_csv(a.outputs / f"llm_{table}.csv", index=False)
    counts.to_csv(a.outputs / "scoring.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
