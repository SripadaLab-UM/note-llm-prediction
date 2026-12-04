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
| [01_build_sample.py](01_build_sample.py) | index notes, inclusion rules, survey scores |
| [05_table1.py](05_table1.py) | participant characteristics and timing |
| [06_concurrent_validity.py](06_concurrent_validity.py) | language-model scores against the baseline self-report |
| [07_prediction.py](07_prediction.py) | language-model scores and later self-report, beyond baseline |
| [09_ambient.py](09_ambient.py) | results by note type (ambient AI documentation or not) |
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
python 05_table1.py synthetic/data outputs outputs
python 06_concurrent_validity.py synthetic/data outputs outputs
python 07_prediction.py synthetic/data outputs outputs
python 09_ambient.py synthetic/data outputs outputs
```

```bash
pytest -q
```

## License

[GPL-3.0-or-later](LICENSE).
