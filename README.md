<!--
This file is part of note-llm-prediction.
Copyright © 2026 The Regents of the University of Michigan. See the License section for full license information.
-->

# Note LLM prediction

Code for "Large Language Model-Scored Clinical Notes to Predict Psychiatric Symptom Change" (manuscript in preparation).

Large language models rate the PHQ-9, GAD-7, PCL-5 and PANSI items from masked psychiatric intake notes. The analyses test agreement with baseline self-report and prediction of week 6 and week 18 self-report beyond baseline measures, in the COMPASS cohort at Michigan Medicine.

This repository holds only the code behind the results in the paper. It contains no data. Clinical notes are protected health information and cannot be shared.

Status: in preparation. The input format, its checks and the made-up example data are in place; the analysis steps are being added one at a time.

## What the code reads

The analysis reads one folder of CSV files described in [docs/data.md](docs/data.md) and in [schema.py](schema.py): participants, clinical notes, survey scores, and the stored answers of the language models. Dates are replaced by days from consent. The study's exports are put into this format before the analysis; that step only renames columns, fixes types and links identifiers. Every rule that decides which notes, people or values enter a result is in this repository.

The language-model answers are stored, not requested again on each run. The code rebuilds every prompt and checks that it is identical to the prompt behind the stored answer it uses.

## Files

| File | What it does |
|---|---|
| [config.py](config.py) | every analysis choice: inclusion rules, models, covariates, cross-validation and bootstrap settings |
| [schema.py](schema.py) | the input tables: grain, keys, columns, allowed values |
| [inputs.py](inputs.py) | reads the input folder and stops with a list of problems if it does not match the schema |
| [synthetic/make_synthetic.py](synthetic/make_synthetic.py) | writes a made-up input folder, so every step runs without study data |
| [tests/](tests) | checks of the input rules, and a guard that fails if any data file is tracked in git |

## Running it

Python 3.12 with the versions in [requirements.txt](requirements.txt), the versions used for the paper's results.

```bash
pip install -r requirements.txt
```

```bash
python synthetic/make_synthetic.py
```

```bash
pytest -q
```

## License

Copyright © 2026 The Regents of the University of Michigan.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but without any warranty; without even the implied warranty of merchantability or fitness for a particular purpose. See the [GNU General Public License](LICENSE) for more details.
