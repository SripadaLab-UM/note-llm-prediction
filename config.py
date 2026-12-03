# This file is part of note-llm-prediction.
# config.py
# Author(s): Aman Taxali.
# Created: 2026-12-03
# Last Modified: 2026-12-03
# Summary: Every analysis choice in one place: inclusion rules, models, covariates, cross-validation and bootstrap settings.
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

"""Analysis settings. Every step reads its choices from here, so a reader can check the paper's Methods against
one file."""

### Sample ###
MIN_WORDS = 50                   # index notes shorter than this (words split on white space) are left out
# Every analysis uses notes within this many days of the baseline survey, so "baseline" describes the same period
# as the note. Prediction and ideation are repeated on every eligible note as a sensitivity analysis.
BASELINE_WINDOW_DAYS = 30

### Language models ###
RATER_MODELS = ["gpt-4.1-mini", "gpt-4.1", "gpt-5.6-terra", "gpt-6-luna", "gpt-6-sol"]  # oldest to newest
GLOBAL_MODEL = "gpt-5.6-terra"   # the one model asked for an overall rating per questionnaire
MASK_MODEL = "gpt-6.1-sol"       # lists questionnaire results and clinician conclusions to remove; not a rater
PRIMARY_VERSION = "llm_rules_deid"
ANSWER_ATTEMPTS = 5              # an item is asked again until the reply is one answer option, at most this often

### Covariates (names from schema.MEASURES and the demographic codes built in 01_build_sample.py) ###
OWN_BASELINE = {"phq9": "phq9_total", "gad7": "gad7_total", "pcl5": "pcl5_total", "pansi_neg": "pansi_neg_mean"}
# PCL-5 is not a covariate for the other outcomes because only participants who endorsed the trauma question
# were asked it.
SYMPTOMS = ["phq9_total", "gad7_total", "pansi_neg_mean", "pansi_pos_mean", "pain_nrs", "assist_total"]
TRAITS = ["neo_total", "isel12_total", "rfq_total"]
DEMOGRAPHICS = ["age", "female", "gender_other", "race_asian", "race_black", "race_other", "hispanic",
                "edu_less_hs", "edu_hs", "edu_some_college", "edu_trade", "edu_associate", "edu_master",
                "edu_doctorate", "dept_uhs", "dept_other"]  # references: male, White, bachelor's, RUB clinics

### Suicidal ideation prediction ###
IDEATION_THRESHOLD = 1           # any ideation = PANSI negative item mean above this ("none of the time" = 1)
CV_FOLDS = 10                    # outer stratified folds for out-of-fold predictions
CV_REPEATS = 10                  # outer splits averaged for the AUC point estimate
INNER_FOLDS = 10                 # folds used to choose the L2 penalty inside each training set
PENALTY_GRID = (-6, 4, 101)      # C values: 101 points evenly spaced in log10 from 1e-6 to 1e4
BOOTSTRAP_RESAMPLES = 500        # out-of-bag bootstrap of participants for the AUC gain interval
SEED = 0

### Reporting ###
# Results leave the secure environment only in cells of at least this many participants (no cells of 1-10, the
# usual suppression rule for health-record data); smaller categories are merged before reporting. No participant
# is left out of any analysis by this rule.
SMALL_CELL = 11
