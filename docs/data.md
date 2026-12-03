<!--
This file is part of note-llm-prediction.
Copyright © 2026 The Regents of the University of Michigan. See README for full license information.
-->

# Input data

The analysis reads one folder of CSV files: UTF-8, comma separated, one header row, blank cells for missing
values. `inputs.py` checks the folder against `schema.py` before any step runs; this page describes the same
tables in words. The study's own exports are turned into this format before the analysis, outside this
repository; that step only renames columns, fixes types and encodings, links identifiers and replaces dates.
Every rule that decides which notes, people or values enter a result is in this repository.

- **Participants** are identified by a pseudonymous code, `person`, the same in every table.
- **Dates** are not stored. Every `day` counts whole days from the participant's consent date (negative before
  consent), so intervals between events keep their exact length.
- **Types:** text, whole number, number, or flag (0 or 1). "May be blank" marks columns that can be missing.
- `python synthetic/make_synthetic.py` writes a made-up example in this format to `synthetic/data/`.

## `participants.csv`

One row: participant. Key: `person`.

| Column | Type | Description |
|---|---|---|
| `person` | text | pseudonymous participant code |
| `age` | number, may be blank | age in years at the baseline survey |
| `gender` | text, may be blank | gender as answered on the baseline survey |
| `race` | text, may be blank | race as answered on the baseline survey; several answers joined by '; ' |
| `hispanic` | text, may be blank | 'yes' or 'no' as answered on the baseline survey |
| `education` | text, may be blank | highest education as answered on the baseline survey |
| `withdrawn_day` | whole number, may be blank | day the participant withdrew; blank if they did not |

## `notes.csv`

One row: clinical note; a visit can have several notes. Key: `person`, `visit`, `note_order`.

| Column | Type | Description |
|---|---|---|
| `person` | text | pseudonymous participant code |
| `visit` | text | visit code from the health record, the same for every note of one visit |
| `note_order` | whole number | order of the note within its visit, by service time, starting at 1 |
| `day` | whole number | day of the visit |
| `status` | text | appointment status in the health record, e.g. 'Completed' |
| `visit_type` | text, may be blank | visit type in the health record |
| `department` | text, may be blank | clinic name in the health record |
| `department_type` | text, may be blank | clinic group: RUB clinics, UHS, or another group |
| `ambient` | flag, may be blank | 1 if the health record marks this note as written with ambient AI documentation |
| `text` | text | note text as written, before any masking |

## `surveys.csv`

One row: participant, wave and measure. Key: `person`, `wave`, `measure`.

| Column | Type | Description |
|---|---|---|
| `person` | text | pseudonymous participant code |
| `wave` | text | survey wave: baseline, week6, week18, month12 |
| `measure` | text | measure name, one of MEASURES |
| `day` | whole number, may be blank | day the survey was completed; blank if the date is unknown |
| `value` | number, may be blank | the score; blank if not answered |

## `llm_items.csv`

One row: participant, note version, model, questionnaire and item. Key: `person`, `visit`, `version`, `model`, `questionnaire`, `item`.

| Column | Type | Description |
|---|---|---|
| `person` | text | pseudonymous participant code |
| `visit` | text | visit code of the rated note, as in notes.csv |
| `version` | text | note version rated, one of VERSIONS |
| `model` | text | language model name |
| `questionnaire` | text | one of QUESTIONNAIRES |
| `item` | whole number | item number as printed in the published questionnaire (one of ITEMS) |
| `answer` | text, may be blank | answer option the model chose; blank if no valid answer after every attempt; the first stored answer if the item was rated in more than one run |
| `value` | number, may be blank | score of the chosen option; blank if no valid answer |
| `prompt_sha256` | text | SHA-256 of the exact prompt text sent, to check the prompt the code builds |

## `llm_global.csv`

One row: participant, note version, model and questionnaire. Key: `person`, `visit`, `version`, `model`, `questionnaire`.

| Column | Type | Description |
|---|---|---|
| `person` | text | pseudonymous participant code |
| `visit` | text | visit code of the rated note, as in notes.csv |
| `version` | text | note version rated, one of VERSIONS |
| `model` | text | language model name |
| `questionnaire` | text | one of QUESTIONNAIRES |
| `value` | number, may be blank | overall rating on the questionnaire's total scale; blank if no valid answer |
| `prompt_sha256` | text | SHA-256 of the exact prompt text sent |

## `mask_replies.csv`

One row: participant and masking pass. Key: `person`, `visit`, `pass`.

| Column | Type | Description |
|---|---|---|
| `person` | text | pseudonymous participant code |
| `visit` | text | visit code of the rated note, as in notes.csv |
| `pass` | text | 'scores' (questionnaire results) or 'assessment' (clinician conclusions) |
| `model` | text | language model that listed the text to remove |
| `reply` | text, may be blank | the model's reply as returned: a JSON object whose 'removals' list holds the text pieces to remove; blank if the call failed |
| `prompt_sha256` | text | SHA-256 of the exact prompt text sent |

## `deid_spans.csv`

One row: identifier found in a note; a note with none has no rows. Key: `person`, `visit`, `span_order`.

| Column | Type | Description |
|---|---|---|
| `person` | text | pseudonymous participant code |
| `visit` | text | visit code of the rated note, as in notes.csv |
| `span_order` | whole number | order of the identifier in the note, starting at 1 |
| `label` | text | kind of identifier the de-identification model reported |
| `text` | text | the identifier text, removed from every masked version |

## Survey measures

`surveys.csv` uses these names in `measure`. Values outside the valid range were set to missing when the folder was built; the loader stops if any remain.

| Measure | Valid range |
|---|---|
| `phq9_total` | 0 to 27 |
| `gad7_total` | 0 to 21 |
| `pcl5_total` | 0 to 80 |
| `pcl5_asked` | 0 to 1 |
| `pansi_neg_mean` | 1 to 5 |
| `pansi_pos_mean` | 1 to 5 |
| `pain_nrs` | 0 to 10 |
| `assist_total` | 0 to 36 |
| `neo_total` | 0 to 56 |
| `isel12_total` | 0 to 36 |
| `rfq_total` | none fixed |

## Item numbers

`item` in `llm_items.csv` is the number printed in the published questionnaire. PANSI negative ideation is items 1, 3, 4, 5, 7, 9, 10 and 11 of the 14-item PANSI (Osman et al., 1998); the other six items measure positive ideation and were not rated.

| Questionnaire | Items rated |
|---|---|
| `phq9` | 1 to 9 |
| `gad7` | 1 to 7 |
| `pcl5` | 1 to 20 |
| `pansi_neg` | 1, 3, 4, 5, 7, 9, 10, 11 |

## Note versions

`version` in `llm_items.csv` and `llm_global.csv`, from least to most masked. Each version is built from the one before it by removing text; the primary analysis uses `llm_rules_deid`.

| Version | What was removed |
|---|---|
| `raw` | nothing |
| `regex` | questionnaire scores found by one regular expression |
| `rules` | questionnaire results found by the masking rules |
| `llm_rules` | questionnaire results listed by the masking model, then the masking rules |
| `llm_rules_deid` | as `llm_rules`, plus identifiers found by the de-identification model |
| `no_assessment_deid` | as `llm_rules_deid`, plus clinician conclusions (risk ratings, impressions, diagnoses) |
