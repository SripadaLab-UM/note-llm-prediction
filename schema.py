# This file is part of note-llm-prediction.
# schema.py
# Author(s): Aman Taxali.
# Created: 2026-12-03
# Last Modified: 2026-12-03
# Summary: The input tables the analysis reads: their grain, keys, columns and allowed values.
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

"""The clean input folder, table by table.

Every analysis step reads the same folder of CSV files (UTF-8, comma separated, one header row). This module
says what each file holds; `inputs.py` checks a folder against it before any step runs, and `docs/data.md`
explains each column in words. A participant is identified by a pseudonymous code (`person`) that is the same
in every table. Dates are not stored: every `day` column counts whole days from the participant's consent date
(negative before consent).
"""

# Waves of the self-report surveys.
WAVES = ["baseline", "week6", "week18", "month12"]

# Survey measures: name -> (lowest valid value, highest valid value). inputs.py stops if any value is outside
# its range, because that means a scoring or export error to fix at the source. None means no fixed range.
MEASURES = {
    "phq9_total": (0, 27),        # PHQ-9 sum of 9 items scored 0-3
    "gad7_total": (0, 21),        # GAD-7 sum of 7 items scored 0-3
    "pcl5_total": (0, 80),        # PCL-5 sum of 20 items scored 0-4; asked only after the trauma question
    "pcl5_asked": (0, 1),         # 1 if the participant endorsed the trauma question and was asked the PCL-5
    "pansi_neg_mean": (1, 5),     # PANSI negative ideation, mean of 8 items scored 1-5
    "pansi_pos_mean": (1, 5),     # PANSI positive ideation, mean of 6 items scored 1-5
    "pain_nrs": (0, 10),          # pain numeric rating scale
    "assist_total": (None, None),  # ASSIST substance involvement score, as scored by the study team
    "neo_total": (0, 56),         # NEO neuroticism composite, 14 items scored 0-4, as scored by the study team
    "isel12_total": (0, 36),      # ISEL-12 sum of 12 items scored 0-3
    "rfq_total": (0, 52),         # RFQ total, as scored by the study team
}

# Note versions the language models rated, from least to most masked. "llm_rules_deid" is the primary version.
VERSIONS = ["raw", "regex", "rules", "llm_rules", "llm_rules_deid", "no_assessment_deid"]

QUESTIONNAIRES = ["phq9", "gad7", "pcl5", "pansi_neg"]

# Item numbers the models rated, as printed in each published questionnaire. PANSI negative ideation is items
# 1, 3, 4, 5, 7, 9, 10 and 11 of the 14-item PANSI (Osman et al., 1998); the other six measure positive ideation.
ITEMS = {
    "phq9": list(range(1, 10)),
    "gad7": list(range(1, 8)),
    "pcl5": list(range(1, 21)),
    "pansi_neg": [1, 3, 4, 5, 7, 9, 10, 11],
}

# Each table: what one row is, the columns that identify a row, and every column as (type, description).
# Types: "str" text, "int" whole number, "float" number, "flag" 0 or 1. A trailing "?" means the value may be blank.
TABLES = {
    "participants": {
        "grain": "one row per participant",
        "key": ["person"],
        "columns": {
            "person": ("str", "pseudonymous participant code"),
            "age": ("float?", "age in years at the baseline survey"),
            "gender": ("str?", "gender as answered on the baseline survey"),
            "race": ("str?", "race as answered on the baseline survey; several answers joined by '; '"),
            "hispanic": ("str?", "'yes' or 'no' as answered on the baseline survey"),
            "education": ("str?", "highest education as answered on the baseline survey"),
            "withdrawn_day": ("int?", "day the participant withdrew; blank if they did not"),
        },
    },
    "notes": {
        "grain": "one row per clinical note; a visit can have several notes",
        "key": ["person", "visit", "note_order"],
        "columns": {
            "person": ("str", "pseudonymous participant code"),
            "visit": ("str", "visit code from the health record, the same for every note of one visit"),
            "note_order": ("int", "order of the note within its visit, by service time, starting at 1"),
            "day": ("int", "day of the visit"),
            "status": ("str", "appointment status in the health record, e.g. 'Completed'"),
            "visit_type": ("str?", "visit type in the health record"),
            "department": ("str?", "clinic name in the health record"),
            "department_type": ("str?", "clinic group: RUB clinics, UHS, or another group"),
            "ambient": ("flag?", "1 if the health record marks this note as written with ambient AI documentation"),
            "text": ("str", "note text as written, before any masking"),
        },
    },
    "surveys": {
        "grain": "one row per participant, wave and measure",
        "key": ["person", "wave", "measure"],
        "columns": {
            "person": ("str", "pseudonymous participant code"),
            "wave": ("str", "survey wave: " + ", ".join(WAVES)),
            "measure": ("str", "measure name, one of MEASURES"),
            "day": ("int?", "day the survey was completed; blank if the date is unknown"),
            "value": ("float?", "the score; blank if not answered"),
        },
    },
    "llm_items": {
        "grain": "one row per participant, note version, model, questionnaire and item",
        "key": ["person", "visit", "version", "model", "questionnaire", "item"],
        "columns": {
            "person": ("str", "pseudonymous participant code"),
            "visit": ("str", "visit code of the rated note, as in notes.csv"),
            "version": ("str", "note version rated, one of VERSIONS"),
            "model": ("str", "language model name"),
            "questionnaire": ("str", "one of QUESTIONNAIRES"),
            "item": ("int", "item number as printed in the published questionnaire (one of ITEMS)"),
            "answer": ("str?", "answer option the model chose; blank if no valid answer after every attempt; "
                               "the first stored answer if the item was rated in more than one run"),
            "value": ("float?", "score of the chosen option; blank if no valid answer"),
            "prompt_sha256": ("str", "SHA-256 of the exact prompt text sent, to check the prompt the code builds"),
        },
    },
    "llm_global": {
        "grain": "one row per participant, note version, model and questionnaire",
        "key": ["person", "visit", "version", "model", "questionnaire"],
        "columns": {
            "person": ("str", "pseudonymous participant code"),
            "visit": ("str", "visit code of the rated note, as in notes.csv"),
            "version": ("str", "note version rated, one of VERSIONS"),
            "model": ("str", "language model name"),
            "questionnaire": ("str", "one of QUESTIONNAIRES"),
            "value": ("float?", "overall rating on the questionnaire's total scale; blank if no valid answer"),
            "prompt_sha256": ("str", "SHA-256 of the exact prompt text sent"),
        },
    },
    "mask_replies": {
        "grain": "one row per participant and masking pass",
        "key": ["person", "visit", "pass"],
        "columns": {
            "person": ("str", "pseudonymous participant code"),
            "visit": ("str", "visit code of the rated note, as in notes.csv"),
            "pass": ("str", "'scores' (questionnaire results) or 'assessment' (clinician conclusions)"),
            "model": ("str", "language model that listed the text to remove"),
            "reply": ("str?", "the model's reply as returned: a JSON object whose 'removals' list holds the text "
                              "pieces to remove; blank if the call failed"),
            "prompt_sha256": ("str", "SHA-256 of the exact prompt text sent"),
        },
    },
    "deid_spans": {
        "grain": "one row per identifier found in a note; a note with none has no rows",
        "key": ["person", "visit", "span_order"],
        "columns": {
            "person": ("str", "pseudonymous participant code"),
            "visit": ("str", "visit code of the rated note, as in notes.csv"),
            "span_order": ("int", "order of the identifier in the note, starting at 1"),
            "label": ("str", "kind of identifier the de-identification model reported"),
            "text": ("str", "the identifier text, removed from every masked version"),
        },
    },
}
