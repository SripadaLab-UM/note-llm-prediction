# Large Language Model-Scored Clinical Notes to Predict Psychiatric Symptom Change

<!-- TODO: preprint link, journal link and the Zenodo DOI of the release -->
[![Preprint](https://img.shields.io/badge/preprint-coming_soon-lightgrey)](#)
[![Paper](https://img.shields.io/badge/paper-in_preparation-lightgrey)](#)
[![DOI](https://img.shields.io/badge/DOI-pending-lightgrey)](#)
[![tests](https://github.com/SripadaLab-UM/note-llm-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/SripadaLab-UM/note-llm-prediction/actions/workflows/tests.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)

<!-- TODO: authors and affiliations -->

Language models read each participant's intake note and answered the PHQ-9, GAD-7, PCL-5 and the PANSI negative subscale one item at a time, as the patient would. We test whether these ratings agree with the patient's own survey, and whether they predict later self-report beyond the baseline self-report.

## Key findings

- **Agreement.** LLM ratings agree with the baseline self-report: r = .48 to .61 across the four questionnaires (786 participants).
- **Prediction.** The rating predicts self-report at week 6 beyond baseline symptoms, traits and demographics (partial r = .11 to .27, all four questionnaires); by week 18, only the PANSI negative subscale (partial r = .16; the others .05 to .07, not significant).
- **Suicidal ideation.** Beyond baseline PANSI and demographics, adding the rating raises the AUC for later ideation by .04 at week 6 (95% CI .02 to .07) and .05 at week 18 (.02 to .10), and by .09 (.01 to .21) and .13 (.01 to .29) in people without ideation at baseline.
- **Note type.** Agreement and prediction are similar for ambient AI and traditional notes, except that the rating predicts later PANSI negative scores more strongly from ambient AI notes (p = .02 at weeks 6 and 18; 75 and 58 ambient notes).

## How it works

```mermaid
flowchart TB
    subgraph prep [" "]
        direction LR
        S1["<b>01</b><br/>Index intake notes"] --> S2["<b>02</b><br/>Remove questionnaire results"]
        S2 --> S3["<b>03</b><br/>Remove identifiers"] --> S4["<b>04</b><br/>Six LLMs rate each item"]
    end
    subgraph analysis ["Independent analyses"]
        direction LR
        S5["<b>05</b><br/>Sample characteristics"]
        S6["<b>06</b><br/>Agreement with baseline"]
        S7["<b>07</b><br/>Prediction beyond baseline"]
        S8["<b>08</b><br/>Later suicidal ideation"]
        S9["<b>09</b><br/>Ambient vs traditional"]
        S11["<b>11</b><br/>Supplementary analyses"]
        S5 ~~~ S6 ~~~ S7 ~~~ S8 ~~~ S9 ~~~ S11
    end
    prep --> analysis --> S10["<b>10</b><br/>Figures and tables"]
    analysis --> S12["<b>12</b><br/>Supplementary figures"]
    style prep fill:none,stroke:none
    style analysis fill:none,stroke:#999,stroke-dasharray:4 3
```

Step 02 removes every score, item answer and severity grade copied from a questionnaire, so a rating cannot simply read the self-report it is tested against. Step 03 removes identifiers with OpenAI Privacy Filter, so the method runs on de-identified text.

Every setting is in [config.py](config.py); the input tables are described in [docs/data.md](docs/data.md). No data are included.

## Results

Figures and tables from the study data. The values each one shows are in `results/<name>_data.csv`.

---
### Participants

![Table 1](results/table1.png)

---
### Prediction of later self-report beyond all baseline measures, and by time to the later survey

![Figure 1](results/figure1.png)

---
### Concurrent validity of LLM ratings

![Figure 2](results/figure2.png)

![Table 2](results/table2.png)

---
### Agreement with baseline self-report across note versions

![Figure 3](results/figure3.png)

---
### LLM scores and prediction of later suicidal ideation

![Figure 4](results/figure4.png)

---
### Results by note type: ambient AI documentation or traditional

![eFigure 1](results/efigure1.png)

---
### Supplement

Suicidal ideation scores at the floor, the global rating, subgroups, care setting, visit type and each rater model: [results/README.md](results/README.md).

## Reproduce

Python 3.12. The steps run end to end on a made-up input folder:

```bash
pip install -r requirements.txt
```

```bash
python synthetic/make_synthetic.py
```

```bash
python 01_build_sample.py synthetic/data outputs
python 02_mask_notes.py synthetic/data outputs outputs
python 03_deidentify.py synthetic/data outputs outputs
python 04_score_notes.py synthetic/data outputs outputs outputs
python 05_table1.py synthetic/data outputs outputs
python 06_concurrent_validity.py synthetic/data outputs outputs
python 07_prediction.py synthetic/data outputs outputs
python 08_suicidal_ideation.py synthetic/data outputs outputs
python 09_ambient.py synthetic/data outputs outputs
python 10_figures.py outputs outputs/results
python 11_supplement.py synthetic/data outputs outputs
python 12_supplement_figures.py outputs outputs/results
```

```bash
pytest -q
```

Step 08 takes hours: it reruns the cross-validation on 500 bootstrap resamples per cell. `config.JOBS` sets the number of CPU cores.

<details>
<summary>Finding identifiers again with OpenAI Privacy Filter</summary>

Step 03 uses the stored identifiers in `deid_spans.csv`. To find them again (open weights, run locally):

```bash
pip install -r requirements-deid.txt
```

```bash
hf download openai/privacy-filter --revision 7ffa9a043d54d1be65afb281eddf0ffbe629385b --include "original/*" --local-dir privacy-filter
```

```bash
python 03_deidentify.py synthetic/data outputs outputs --run-filter privacy-filter/original
```

</details>

<details>
<summary>Files</summary>

| File | Contents |
|---|---|
| [config.py](config.py) | analysis settings |
| [schema.py](schema.py) | input tables |
| [inputs.py](inputs.py) | reads and checks the input folder |
| [stats.py](stats.py) | statistics used by the steps |
| [scores.py](scores.py) | language-model questionnaire scores and demographic covariates |
| [instruments.py](instruments.py) | the rated questionnaires: instructions, answer options, items |
| [masking.py](masking.py) | rules and prompts that remove questionnaire results and clinician conclusions |
| [prompts.py](prompts.py) | rating prompts: one item per call, and one overall rating per questionnaire |
| [llm.py](llm.py) | language-model calls and answer checks |
| [deid.py](deid.py) | identifiers found by OpenAI Privacy Filter |
| [01_build_sample.py](01_build_sample.py) | index notes, inclusion rules, survey scores |
| [02_mask_notes.py](02_mask_notes.py) | note versions without questionnaire results or clinician conclusions |
| [03_deidentify.py](03_deidentify.py) | identifiers removed; the six rated note versions |
| [04_score_notes.py](04_score_notes.py) | language-model answers to each item, and overall ratings, checked against their prompts |
| [05_table1.py](05_table1.py) | participant characteristics and timing |
| [06_concurrent_validity.py](06_concurrent_validity.py) | language-model scores against the baseline self-report |
| [07_prediction.py](07_prediction.py) | language-model scores and later self-report, beyond baseline, and by time to the later survey |
| [08_suicidal_ideation.py](08_suicidal_ideation.py) | language-model score and later suicidal ideation (AUC gain) |
| [09_ambient.py](09_ambient.py) | results by note type (ambient AI documentation or not) |
| [10_figures.py](10_figures.py) | figures, the values each plots, and summary tables |
| [11_supplement.py](11_supplement.py) | supplementary analyses: scores at the floor, global rating, subgroups, care setting, visit type, rater models |
| [12_supplement_figures.py](12_supplement_figures.py) | supplementary figures and tables |
| [style.py](style.py) | figure and table style: type, colors, sizes, number formats |
| [results/](results) | figures and tables from the study data |
| [synthetic/make_synthetic.py](synthetic/make_synthetic.py) | made-up input folder |
| [tests/](tests) | tests |

</details>

## Citation

<!-- TODO: replace with the preprint or journal reference -->
```bibtex
@article{TODO,
  title   = {Large Language Model-Scored Clinical Notes to Predict Psychiatric Symptom Change},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO},
  doi     = {TODO}
}
```

## License

[GPL-3.0-or-later](LICENSE).
