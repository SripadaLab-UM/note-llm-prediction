# Note LLM prediction

Code for "Large Language Model-Scored Clinical Notes to Predict Psychiatric Symptom Change" (in preparation).

No data are included. The code reads a folder of CSV files described in [docs/data.md](docs/data.md).

## Files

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
| [07_prediction.py](07_prediction.py) | language-model scores and later self-report, beyond baseline |
| [08_suicidal_ideation.py](08_suicidal_ideation.py) | language-model score and later suicidal ideation (AUC gain) |
| [09_ambient.py](09_ambient.py) | results by note type (ambient AI documentation or not) |
| [10_figures.py](10_figures.py) | figures, the values each plots, and summary tables |
| [results/](results) | figures and tables from the study data |
| [synthetic/make_synthetic.py](synthetic/make_synthetic.py) | made-up input folder |
| [tests/](tests) | tests |

## Running it

Python 3.12.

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
```

Step 08 takes hours: it reruns the cross-validation on 500 bootstrap resamples per cell. `config.JOBS` sets the number of CPU cores.

Step 03 uses the stored identifiers in `deid_spans.csv`. To find them again with OpenAI Privacy Filter (open weights, run locally):

```bash
pip install -r requirements-deid.txt
```

```bash
hf download openai/privacy-filter --revision 7ffa9a043d54d1be65afb281eddf0ffbe629385b --include "original/*" --local-dir privacy-filter
```

```bash
python 03_deidentify.py synthetic/data outputs outputs --run-filter privacy-filter/original
```

```bash
pytest -q
```

## Results

From the study data. Each figure's plotted values are in `results/<figure>_data.csv`; participant characteristics and agreement are in [results/tables.md](results/tables.md).

---
### Prediction of follow-up self-report beyond all baseline measures

![Figure 1](results/figure1.png)

---
### Concurrent validity of LLM ratings

![Figure 2](results/figure2.png)

---
### Agreement with baseline self-report across note versions

![Figure 3](results/figure3.png)

---
### LLM scores and prediction of later suicidal ideation

![Figure 4](results/figure4.png)

---
### Results by note type: ambient AI documentation or traditional

![eFigure 1](results/efigure1.png)

## License

[GPL-3.0-or-later](LICENSE).
