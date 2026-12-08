# SPDX-License-Identifier: GPL-3.0-or-later
"""Every analysis setting, in one place."""

### Sample ###
MIN_WORDS = 50                   # shorter index notes are left out
BASELINE_WINDOW_DAYS = 30        # notes within this many days of the baseline survey, in every analysis

### Language models ###
RATER_MODELS = ["gpt-4.1-mini", "gpt-4.1", "gpt-5.6-terra", "gpt-6-luna", "gpt-6-sol",
                "gpt-6.2-astra"]  # oldest to newest
GLOBAL_MODEL = "gpt-5.6-terra"   # overall rating per questionnaire
MASK_MODEL = "gpt-6.1-sol"       # finds text to mask; not a rater
MASK_EFFORT = "low"              # reasoning effort of the masking calls
DEID_MODEL = "openai/privacy-filter"  # finds identifiers; code github.com/openai/privacy-filter at f7f00ca

### Rating ###
PRIMARY_VERSION = "llm_rules_deid"  # note version for the main results
ANSWER_ATTEMPTS = 5              # tries per prompt to get a valid answer
RATE_EFFORT = "medium"           # reasoning effort of the rating calls
CALL_RETRIES = 3                 # retries of a call that fails (no reply), each after a longer wait
RETRY_WAIT = 30                  # seconds before the first retry; doubles each time

### Covariates (schema.MEASURES names and demographic codes built from participants.csv) ###
OWN_BASELINE = {"phq9": "phq9_total", "gad7": "gad7_total", "pcl5": "pcl5_total", "pansi_neg": "pansi_neg_total"}
# PCL-5 is left out: only participants who endorsed the trauma question were asked it.
SYMPTOMS = ["phq9_total", "gad7_total", "pansi_neg_total", "pansi_pos_total", "pain_nrs", "assist_total"]
TRAITS = ["neo_total", "isel12_total", "rfq_total"]
DEMOGRAPHICS = ["age", "female", "gender_other", "race_asian", "race_black", "race_other", "hispanic",
                "edu_less_hs", "edu_hs", "edu_some_college", "edu_trade", "edu_associate", "edu_master",
                "edu_doctorate", "dept_uhs", "dept_other"]  # references: male, White, bachelor's, RUB clinics

### Prediction ###
OUTCOME_WAVES = ["week6", "week18"]  # later surveys predicted from the note
HORIZON_BANDS = {"0-3 weeks": (0, 20), "3-8 weeks": (21, 55), "8-16 weeks": (56, 111),
                 "16+ weeks": (112, None)}  # days from the note (or the baseline survey) to the later survey

### Suicidal ideation ###
IDEATION_THRESHOLD = 8           # any ideation = PANSI negative total above this (8 = 'none of the time' on every item)

### Cross-validation and bootstrap ###
CV_FOLDS = 10                    # outer folds
CV_REPEATS = 10                  # outer splits averaged
INNER_FOLDS = 10                 # folds for choosing the L2 penalty
PENALTY_GRID = (-6, 4, 101)      # C from 1e-6 to 1e4, 101 log-spaced values
BOOTSTRAP_RESAMPLES = 500        # for the AUC gain interval
DIFFERENCE_RESAMPLES = 2000      # bootstrap resamples and shuffles for the note-type difference in r
JOBS = -1                        # CPU cores for the cross-validation (-1 = all); results are the same
SEED = 0                         # for folds and bootstrap resamples
