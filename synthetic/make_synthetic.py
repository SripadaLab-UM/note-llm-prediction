# SPDX-License-Identifier: GPL-3.0-or-later
"""Write a made-up input folder that matches `schema.py`.

    python synthetic/make_synthetic.py                 # writes synthetic/data/
    python synthetic/make_synthetic.py --people 50 --out /tmp/example

Nothing here comes from study data; made-up symptom levels drive the surveys, notes and model answers.
"""
import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import llm  # noqa: E402
import instruments  # noqa: E402
import masking  # noqa: E402
import prompts  # noqa: E402
import schema  # noqa: E402

first_step = importlib.import_module("01_build_sample")
mask_step = importlib.import_module("02_mask_notes")
deid_step = importlib.import_module("03_deidentify")

LABELS = {q: {float(v): label for v, label in spec["options"]} for q, spec in instruments.QUESTIONNAIRES.items()}
ITEMS = {"phq9": (9, 0, 3), "gad7": (7, 0, 3), "pcl5": (20, 0, 4), "pansi_neg": (8, 1, 5)}
GENDERS = ["Female", "Male", "Non-binary", "Prefer not to answer"]
RACES = ["White", "Asian", "Black or African American", "White; Asian", "Other"]
EDUCATION = ["High school graduate", "Some college", "Bachelor's degree", "Master's degree", "Doctorate"]
DEPARTMENTS = [("RUB PSYCH ADULT", "RUB clinics"), ("UHS PSYCHIATRY", "UHS"), ("PRIMARY CARE BH", "Other")]
FILLER = ("Patient presents for intake. Reports stress at work and trouble sleeping for several months. "
          "Lives with partner and works full time. Describes low energy, worry about finances and less interest "
          "in hobbies. Appetite is unchanged. Denies alcohol or drug use. No prior psychiatric admissions. "
          "No acute safety concerns voiced today. Plan to follow up in clinic, start therapy and review "
          "medication options at the next visit.")


def sha(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def make(people: int, seed: int) -> dict[str, pd.DataFrame]:
    """Symptom levels drawn for each made-up person drive the survey scores, the note text and the model answers, so
    the analysis steps find relations of a plausible size."""
    rng = np.random.default_rng(seed)
    persons = [f"S{i:04d}" for i in range(1, people + 1)]
    level = rng.normal(size=people)            # each person's symptom level, shared by every measure
    trauma = rng.random(people) < 0.55

    participants = pd.DataFrame({
        "person": persons,
        "age": rng.integers(18, 75, people).astype(float),
        "gender": rng.choice(GENDERS, people, p=[0.6, 0.33, 0.04, 0.03]),
        "race": rng.choice(RACES, people, p=[0.65, 0.12, 0.1, 0.05, 0.08]),
        "hispanic": rng.choice(["yes", "no", None], people, p=[0.08, 0.9, 0.02]),
        "education": rng.choice(EDUCATION, people),
    })

    ### Notes: one index visit per person, sometimes split into two notes, and a later follow-up visit ###
    notes, index_day = [], []
    for i, p in enumerate(persons):
        department, department_type = DEPARTMENTS[rng.integers(len(DEPARTMENTS))]
        day = int(rng.integers(-40, 30))
        index_day.append(day if rng.random() > 0.02 else None)     # a few have no index day
        phq = int(np.clip(round(10 + 5 * level[i] + rng.normal(0, 3)), 0, 27))
        text = f"{FILLER} PHQ-9 score today {phq}. Mood low most days." if rng.random() < 0.7 else FILLER
        if rng.random() < 0.05:
            text = "Brief check-in."      # shorter than the minimum note length
        parts = [text] if rng.random() < 0.8 else [text, "Addendum: safety plan reviewed with patient."]
        ambient = int(rng.random() < 0.12)
        for k, t in enumerate(parts, 1):
            notes.append(dict(person=p, visit=str(100000 + 3 * i), note_order=k, day=day, status="Completed",
                              visit_type="NEW PATIENT", department=department,
                              department_type=department_type, ambient=ambient, text=t))
        if rng.random() < 0.05:            # a second visit the same day, with a larger visit number
            notes.append(dict(person=p, visit=str(100001 + 3 * i), note_order=1, day=day, status="Completed",
                              visit_type="RETURN PATIENT", department=department, department_type=department_type,
                              ambient=0, text="Same-day visit. " + FILLER))
        notes.append(dict(person=p, visit=str(100002 + 3 * i), note_order=1, day=day + int(rng.integers(20, 90)),
                          status=rng.choice(["Completed", "Canceled"]), visit_type="RETURN PATIENT",
                          department=department, department_type=department_type, ambient=0,
                          text="Follow-up visit. " + FILLER))
    notes = pd.DataFrame(notes)
    participants["index_day"] = pd.array(index_day, dtype="Int64")

    ### Surveys: scores follow each person's level, drifting a little between waves ###
    surveys = []
    days = {"baseline": (0, 10), "week6": (40, 50), "week18": (120, 135), "month12": (360, 380)}
    answered = {"baseline": 1.0, "week6": 0.75, "week18": 0.65, "month12": 0.5}
    for i, p in enumerate(persons):
        for wave in schema.WAVES:
            if rng.random() > answered[wave]:
                continue
            day = int(rng.integers(*days[wave])) if rng.random() > 0.02 else None
            z = level[i] * (1.0 if wave == "baseline" else 0.8) + rng.normal(0, 0.6)
            values = {
                "phq9_total": 10 + 5 * z, "gad7_total": 8 + 4.5 * z, "pain_nrs": 4 + 2 * z,
                "pcl5_total": 30 + 15 * z if trauma[i] else None, "pcl5_asked": float(trauma[i]),
                "pansi_neg_total": 8 * (1.4 + 0.5 * z + rng.normal(0, 0.3)), "pansi_pos_total": 6 * (3.5 - 0.6 * z),
                "assist_total": max(0.0, 8 + 6 * rng.normal()), "neo_total": 30 + 8 * z,
                "isel12_total": 24 - 5 * z, "rfq_total": 26 + 8 * rng.normal(),
            }
            if wave != "baseline":     # traits are asked once
                for m in ("neo_total", "isel12_total", "rfq_total", "pcl5_asked"):
                    values.pop(m)
            for measure, value in values.items():
                lo, hi = schema.MEASURES[measure]
                if value is not None:
                    value = float(np.clip(round(value, 2), lo, hi))
                surveys.append(dict(person=p, wave=wave, measure=measure, day=day, value=value))
    surveys = pd.DataFrame(surveys)

    ### Stored model outputs ###
    index = first_step.join_notes(first_step.index_visits(notes, participants)).set_index("person")["text"]
    items, globals_, replies, spans = [], [], [], []
    for i, p in enumerate(persons):
        visit = str(100000 + 3 * i)        # the index visit written above
        for version_index, version in enumerate(schema.VERSIONS):
            # more masking leaves less in the note, so answers follow the person's level less closely
            signal = 1.0 - 0.08 * version_index
            for model in config.RATER_MODELS:
                for questionnaire, (n_items, lo, hi) in ITEMS.items():
                    if questionnaire == "pcl5" and not trauma[i]:
                        continue
                    for item in schema.ITEMS[questionnaire]:
                        if rng.random() < 0.002:
                            answer, value = None, None    # no valid answer after every attempt
                        else:
                            v = lo + (hi - lo) * (0.35 + 0.18 * signal * level[i] + rng.normal(0, 0.18))
                            value = float(np.clip(round(v), lo, hi))
                            answer = LABELS[questionnaire][value]
                        items.append(dict(person=p, visit=visit, version=version, model=model, questionnaire=questionnaire,
                                          item=item, answer=answer, value=value,
                                          prompt_sha256=sha("item", p, version, questionnaire, item)))
            for questionnaire, (n_items, lo, hi) in ITEMS.items():
                if questionnaire == "pcl5" and not trauma[i]:
                    continue
                total = n_items * (lo + (hi - lo) * (0.35 + 0.18 * signal * level[i])) + rng.normal(0, 2)
                globals_.append(dict(person=p, visit=visit, version=version, model=config.GLOBAL_MODEL,
                                     questionnaire=questionnaire,
                                     value=float(np.clip(round(total), n_items * lo, n_items * hi)),
                                     prompt_sha256=sha("global", p, version, questionnaire)))
        raw = index.get(p, "")
        scores = json.dumps({"removals": [{"text": "PHQ-9 score today"}]}) if rng.random() > 0.02 else "not json"
        assessment = json.dumps({"removals": [{"text": "No acute safety concerns voiced today."}]})
        replies.append(dict(person=p, visit=visit, pass_="scores", model=config.MASK_MODEL, reply=scores,
                            prompt_sha256=llm.sha256(masking.scores_prompt(raw))))
        llm_rules = masking.llm_rules_version(raw, scores)[0]
        replies.append(dict(person=p, visit=visit, pass_="assessment", model=config.MASK_MODEL, reply=assessment,
                            prompt_sha256=llm.sha256(masking.assessment_prompt(llm_rules))))
        if rng.random() < 0.3:
            spans.append(dict(person=p, visit=visit, span_order=1, text="today"))
    globals_ = pd.DataFrame(globals_)
    globals_ = globals_[globals_["version"] == config.PRIMARY_VERSION].reset_index(drop=True)  # rated once per note
    tables = {"participants": participants, "notes": notes, "surveys": surveys,
              "llm_items": pd.DataFrame(items), "llm_global": globals_,
              "mask_replies": pd.DataFrame(replies).rename(columns={"pass_": "pass"}),
              "deid_spans": pd.DataFrame(spans, columns=list(schema.TABLES["deid_spans"]["columns"]))}
    hash_rated_prompts(tables)
    return tables


def hash_rated_prompts(tables: dict[str, pd.DataFrame]) -> None:
    """Replace the placeholder hashes of answers about rated notes with the hashes of the prompts the code builds;
    answers about notes the analysis leaves out keep a placeholder hash."""
    sample, index_notes, _ = first_step.build(tables)
    index_notes = index_notes[index_notes["person"].isin(sample.loc[sample["eligible"], "person"])]
    versions, _, _ = mask_step.build(index_notes, tables["mask_replies"])
    rated, _ = deid_step.build(versions, tables["deid_spans"])
    notes = rated.set_index(["person", "visit", "version"])["text"]
    for table, prompt_of in (("llm_items", lambda r, t: prompts.item_prompt(r.questionnaire, r.item, t)),
                             ("llm_global", lambda r, t: prompts.global_prompt(r.questionnaire, t))):
        frame = tables[table]
        done = {}
        for i, row in zip(frame.index, frame.itertuples()):
            note = notes.get((row.person, row.visit, row.version))
            if note is not None:
                k = (row.person, row.visit, row.version, row.questionnaire, getattr(row, "item", 0))
                if k not in done:
                    done[k] = llm.sha256(prompt_of(row, note))
                frame.at[i, "prompt_sha256"] = done[k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", type=int, default=300)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, table in make(a.people, a.seed).items():
        table[list(schema.TABLES[name]["columns"])].to_csv(a.out / f"{name}.csv", index=False)
    print(f"wrote {len(schema.TABLES)} tables for {a.people} made-up people to {a.out}")


if __name__ == "__main__":
    main()
