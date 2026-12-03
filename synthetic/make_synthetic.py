# This file is part of note-llm-prediction.
# synthetic/make_synthetic.py
# Author(s): Aman Taxali.
# Created: 2026-12-03
# Last Modified: 2026-12-03
# Summary: Writes a small made-up input folder in the format of schema.py, so every step can run without study data.
# Notes: See README file for documentation and full license information.
#
# Copyright © 2026 The Regents of the University of Michigan
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.

"""Write a made-up input folder that matches `schema.py`.

    python synthetic/make_synthetic.py                 # writes synthetic/data/
    python synthetic/make_synthetic.py --people 50 --out /tmp/example

Nothing here comes from study data. Symptom levels are drawn for each made-up person and drive the survey
scores, the note text and the model answers, so the analysis steps find relations of a plausible size.
`prompt_sha256` holds a hash of a placeholder, not of a real prompt.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import schema  # noqa: E402

ITEMS = {"phq9": (9, 0, 3), "gad7": (7, 0, 3), "pcl5": (20, 0, 4), "pansi_neg": (8, 1, 5)}
GENDERS = ["Female", "Male", "Non-binary", "Prefer not to answer"]
RACES = ["White", "Asian", "Black or African American", "White; Asian", "Other"]
EDUCATION = ["High school graduate", "Some college", "Bachelor's degree", "Master's degree", "Doctorate"]
DEPARTMENTS = [("RUB PSYCH ADULT", "RUB Clinics"), ("UHS PSYCHIATRY", "UHS"), ("PRIMARY CARE BH", "Other")]
FILLER = ("Patient presents for intake. Reports stress at work and trouble sleeping. Lives with partner. "
          "No acute safety concerns voiced today. Plan to follow up in clinic and start therapy.")


def sha(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def make(people: int, seed: int) -> dict[str, pd.DataFrame]:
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
        "withdrawn_day": np.where(rng.random(people) < 0.03, rng.integers(20, 300, people), None),
    })

    ### Notes: one index visit per person, sometimes split into two notes, and a later follow-up visit ###
    notes = []
    for i, p in enumerate(persons):
        department, department_type = DEPARTMENTS[rng.integers(len(DEPARTMENTS))]
        day = int(rng.integers(-40, 30))
        phq = int(np.clip(round(10 + 5 * level[i] + rng.normal(0, 3)), 0, 27))
        text = f"{FILLER} PHQ-9 score today {phq}. Mood low most days." if rng.random() < 0.7 else FILLER
        if rng.random() < 0.05:
            text = "Brief check-in."      # shorter than the minimum note length
        parts = [text] if rng.random() < 0.8 else [text, "Addendum: safety plan reviewed with patient."]
        ambient = int(rng.random() < 0.12)
        for k, t in enumerate(parts, 1):
            notes.append(dict(person=p, visit=f"V{i:05d}A", note_order=k, day=day, status="Completed",
                              visit_type="NEW PATIENT", department=department,
                              department_type=department_type, ambient=ambient, text=t))
        notes.append(dict(person=p, visit=f"V{i:05d}B", note_order=1, day=day + int(rng.integers(20, 90)),
                          status=rng.choice(["Completed", "Canceled"]), visit_type="RETURN PATIENT",
                          department=department, department_type=department_type, ambient=0,
                          text="Follow-up visit. " + FILLER))
    notes = pd.DataFrame(notes)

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
                "pansi_neg_mean": 1.4 + 0.5 * z + rng.normal(0, 0.3), "pansi_pos_mean": 3.5 - 0.6 * z,
                "assist_total": max(0.0, 8 + 6 * rng.normal()), "neo_total": 30 + 8 * z,
                "isel12_total": 24 - 5 * z, "rfq_total": 26 + 8 * rng.normal(),
            }
            if wave != "baseline":     # traits are asked once
                for m in ("neo_total", "isel12_total", "rfq_total", "pcl5_asked"):
                    values.pop(m)
            for measure, value in values.items():
                lo, hi = schema.MEASURES[measure]
                if value is not None and lo is not None:
                    value = float(np.clip(round(value, 2), lo, hi))
                surveys.append(dict(person=p, wave=wave, measure=measure, day=day, value=value))
    surveys = pd.DataFrame(surveys)

    ### Stored model outputs ###
    items, globals_, replies, spans = [], [], [], []
    for i, p in enumerate(persons):
        visit = f"V{i:05d}A"               # the index visit written above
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
                            answer = f"option {int(value)}"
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
        replies.append(dict(person=p, visit=visit, pass_="scores", model=config.MASK_MODEL,
                            reply=json.dumps({"removals": [{"text": "PHQ-9 score today"}]})
                            if rng.random() > 0.02 else "not json", prompt_sha256=sha("mask", p, "scores")))
        replies.append(dict(person=p, visit=visit, pass_="assessment", model=config.MASK_MODEL,
                            reply=json.dumps({"removals": [{"text": "No acute safety concerns voiced today."}]}),
                            prompt_sha256=sha("mask", p, "assessment")))
        if rng.random() < 0.3:
            spans.append(dict(person=p, visit=visit, span_order=1, label="private_date", text="today"))
    mask_replies = pd.DataFrame(replies).rename(columns={"pass_": "pass"})

    return {"participants": participants, "notes": notes, "surveys": surveys,
            "llm_items": pd.DataFrame(items), "llm_global": pd.DataFrame(globals_),
            "mask_replies": mask_replies,
            "deid_spans": pd.DataFrame(spans, columns=list(schema.TABLES["deid_spans"]["columns"]))}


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
