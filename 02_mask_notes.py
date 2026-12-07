# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 02: note versions with questionnaire results, then clinician conclusions, removed (masking.py).

    python 02_mask_notes.py <input folder> <step 01 outputs> <output folder> [--call-model] [--workers N]

Index notes of at least config.MIN_WORDS words:
    raw            the note as written
    regex          numbers after a questionnaire name removed
    rules          every questionnaire's results removed by rules
    llm_rules      the results config.MASK_MODEL lists in the raw note removed (scores pass), then the rules
    no_assessment  the conclusions config.MASK_MODEL lists in llm_rules removed (assessment pass), then the
                   assessment rules; step 03 removes identifiers from this and llm_rules

The model's replies come from mask_replies.csv; each prompt is rebuilt and must match its stored SHA-256. A note
without a stored reply stops the step, unless --call-model asks config.MASK_MODEL (llm.ask_each); a call that fails
stops the step after the other replies are saved, and a rerun asks only what is still missing.

Writes to the output folder:
    note_versions.csv        person, visit, version, text
    masking.csv              notes per pass and reply status
    mask_replies_called.csv  with --call-model: its replies, in the mask_replies.csv format, each saved as it
                             arrives; a rerun with --call-model into the same folder counts them as stored
"""
import argparse
from pathlib import Path

import pandas as pd

import config
import llm
import masking
from inputs import InputError, read_inputs

PASSES = {"scores": masking.scores_prompt, "assessment": masking.assessment_prompt}
RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "removals", "strict": True,
                                                          "schema": masking.SPAN_SCHEMA}}


def ask(prompt: str) -> str:
    """config.MASK_MODEL's reply to one pass prompt."""
    return llm.chat(config.MASK_MODEL, [{"role": "user", "content": prompt}], config.MASK_EFFORT, RESPONSE_FORMAT)


def replies_for(name: str, prompts: pd.DataFrame, stored: pd.DataFrame, call: bool, workers: int = 1,
                save: Path | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """The reply for each note's prompt in one pass, by (person, visit), and the rows of any new calls. Stops if a
    stored reply was given another prompt or model, a reply is missing and call is False, or a call failed."""
    key = ["person", "visit"]
    rows = prompts.merge(stored[stored["pass"] == name], on=key, how="left", indicator=True)
    missing = rows["_merge"] == "left_only"
    wrong = ~missing & ((rows["prompt_sha256"] != rows["prompt"].map(llm.sha256))
                        | (rows["model"] != config.MASK_MODEL))
    if wrong.any():
        raise InputError(f"mask_replies.csv: {wrong.sum()} '{name}' replies were given another prompt or model "
                         f"than this code builds ({config.MASK_MODEL})")
    if missing.any() and not call:
        raise InputError(f"mask_replies.csv: no '{name}' reply for {missing.sum()} notes (--call-model asks the model)")
    columns = list(stored.columns)

    def answer(job: dict) -> dict:
        return {**job, "pass": name, "model": config.MASK_MODEL, "reply": ask(job["prompt"]),
                "prompt_sha256": llm.sha256(job["prompt"])}

    out = llm.ask_each(rows.loc[missing, [*key, "prompt"]].to_dict("records"), answer, f"masking {name}", columns,
                       workers, save, blank=lambda row: not row["reply"])
    called = pd.DataFrame(out, columns=columns)
    if len(called) < missing.sum():
        raise InputError(f"masking: {missing.sum() - len(called)} '{name}' calls failed; run again with --call-model "
                         "to ask only those")
    replies = rows.set_index(key)["reply"]
    replies.update(called.set_index(key)["reply"])
    return replies, called


def build(index_notes: pd.DataFrame, stored: pd.DataFrame, call: bool = False, workers: int = 1,
          save: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The note versions (long format), reply statuses per pass, and the replies of new calls."""
    notes = index_notes.set_index(["person", "visit"])["text"]
    versions = {"raw": notes, "regex": notes.map(masking.regex_version), "rules": notes.map(masking.rules_version)}
    scores, called_scores = replies_for("scores", notes.map(masking.scores_prompt).rename("prompt").reset_index(),
                                        stored, call, workers, save)
    done = [masking.llm_rules_version(text, scores[key]) for key, text in notes.items()]
    versions["llm_rules"] = pd.Series([text for text, _ in done], notes.index)
    status = {"scores": [s for _, s in done]}
    assess, called_assess = replies_for("assessment", versions["llm_rules"].map(masking.assessment_prompt)
                                        .rename("prompt").reset_index(), stored, call, workers, save)
    done = [masking.no_assessment_version(text, assess[key]) for key, text in versions["llm_rules"].items()]
    versions["no_assessment"] = pd.Series([text for text, _ in done], notes.index)
    status["assessment"] = [s for _, s in done]
    long = pd.concat({v: t.rename("text") for v, t in versions.items()}, names=["version"]).reset_index()
    long = long[["person", "visit", "version", "text"]]
    counts = pd.DataFrame([(name, s, n) for name, values in status.items()
                           for s, n in pd.Series(values, dtype=str).value_counts().items()],
                          columns=["pass", "status", "n"])
    return long, counts, pd.concat([called_scores, called_assess], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("outputs", type=Path)
    ap.add_argument("--call-model", action="store_true", help="ask config.MASK_MODEL for missing replies (paid)")
    ap.add_argument("--workers", type=int, default=1, help="prompts asked at a time with --call-model")
    a = ap.parse_args()
    stored = read_inputs(a.inputs, ["mask_replies"])["mask_replies"]
    a.outputs.mkdir(parents=True, exist_ok=True)
    save = a.outputs / "mask_replies_called.csv"
    if a.call_model and save.exists():  # replies an earlier --call-model run saved here count as stored
        earlier = pd.read_csv(save, dtype=str, keep_default_na=False, na_values=[""])
        stored = pd.concat([stored, earlier], ignore_index=True).drop_duplicates(["person", "visit", "pass"])
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    index_notes = pd.read_csv(a.step01 / "index_notes.csv", dtype=str, keep_default_na=False)
    index_notes = index_notes[index_notes["person"].isin(sample.loc[sample["eligible"], "person"])]
    versions, counts, _ = build(index_notes, stored, a.call_model, a.workers, save if a.call_model else None)
    versions.to_csv(a.outputs / "note_versions.csv", index=False)
    counts.to_csv(a.outputs / "masking.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
