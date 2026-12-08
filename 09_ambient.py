# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 09: do the results hold for notes written with ambient AI documentation?

    python 09_ambient.py <input folder> <step 01 output folder> <output folder>

Agreement within each note type, the score x note type interaction on later self-report, and the partial r within
each note type with the difference between them.

Writes to the output folder:
    ambient_agreement.csv    questionnaire, note_type, n, r, lo, hi, p
    ambient_interaction.csv  questionnaire, wave, n, n_ambient, coef (score x ambient), lo, hi, p
    ambient_difference.csv   questionnaire, result (agreement, week6, week18), note_type (ambient AI, traditional,
                             difference), n, r, lo, hi, p. Within a note type: partial r with Fisher 95% CI and p.
                             Difference: r ambient minus r traditional, bootstrap 95% percentile CI (resampled within
                             each note type) and permutation p (note type shuffled).
"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import zscore

import config
import schema
import stats
from inputs import read_inputs
from scores import demographic_codes, llm_scores

NOTE_TYPES = {"ambient AI": 1.0, "traditional": 0.0}
prediction_covariates = importlib.import_module("07_prediction").covariates


def partial(frame: pd.DataFrame, outcome: str, covariates: list[str]) -> dict:
    """stats.partial_r of score and outcome given the covariates."""
    result = stats.partial_r(frame[outcome].to_numpy(float), frame["score"].to_numpy(float),
                             frame[covariates].to_numpy(float))
    return {name: result[name] for name in ("n", "r", "lo", "hi", "p")}


def prepare(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analysis-sample people with a known note type and demographic codes, and their index note's scores."""
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    people = people[people["ambient"].notna()]
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    llm = llm[llm["version"] == config.PRIMARY_VERSION]
    llm = llm.merge(people[["visit"]].reset_index(), on=["person", "visit"])    # the index note only
    return people, llm


def build(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agreement rows by note type, and the interaction rows."""
    people, llm = prepare(sample, tables)
    agreement, interactions = [], []
    for questionnaire in schema.QUESTIONNAIRES:
        own = f"{config.OWN_BASELINE[questionnaire]}_baseline"
        score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"]
        frame = people.assign(score=score.reindex(people.index))
        rows = frame.reindex(columns=["score", own, "ambient", *config.DEMOGRAPHICS]).astype(float).dropna()
        for note_type, flag in NOTE_TYPES.items():
            agreement.append(dict(questionnaire=questionnaire, note_type=note_type,
                                  **partial(rows[rows["ambient"] == flag], own, config.DEMOGRAPHICS)))
        covariates = prediction_covariates(questionnaire, "+ demographics")     # own baseline first
        for wave in config.OUTCOME_WAVES:
            outcome = f"{config.OWN_BASELINE[questionnaire]}_{wave}"
            rows = frame.reindex(columns=["score", outcome, "ambient", *covariates]).astype(float).dropna()
            Z = np.column_stack([zscore(rows[own], ddof=1), rows[covariates[1:]].to_numpy(float)])
            result = stats.interaction(zscore(rows[outcome], ddof=1), zscore(rows["score"], ddof=1),
                                       rows["ambient"].to_numpy(float), Z)
            interactions.append(dict(questionnaire=questionnaire, wave=wave, n=len(rows),
                                     n_ambient=int(rows["ambient"].sum()),
                                     **{k: result[k] for k in ("coef", "lo", "hi", "p")}))
    return pd.DataFrame(agreement), pd.DataFrame(interactions)


def residual_r(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> float:
    """Partial r of x and y given Z (as stats.partial_r, without its checks)."""
    D = np.column_stack([np.ones(len(y)), Z])
    both = np.column_stack([y, x])
    res = both - D @ np.linalg.lstsq(D, both, rcond=None)[0]
    return float(np.corrcoef(res[:, 0], res[:, 1])[0, 1])


def gap(y: np.ndarray, x: np.ndarray, Z: np.ndarray, ambient: np.ndarray) -> float:
    a, t = ambient == 1, ambient == 0
    return residual_r(y[a], x[a], Z[a]) - residual_r(y[t], x[t], Z[t])


def differences(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Partial r within each note type and their difference: agreement given DEMOGRAPHICS; later self-report given
    step 07's "+ demographics" covariates."""
    people, llm = prepare(sample, tables)
    resamples = config.DIFFERENCE_RESAMPLES
    rng = np.random.default_rng(config.SEED)
    rows = []
    for questionnaire in schema.QUESTIONNAIRES:
        own = f"{config.OWN_BASELINE[questionnaire]}_baseline"
        score = llm[llm["questionnaire"] == questionnaire].set_index("person")["item_sum"]
        frame = people.assign(score=score.reindex(people.index))
        cells = [("agreement", own, list(config.DEMOGRAPHICS))]
        cells += [(wave, f"{config.OWN_BASELINE[questionnaire]}_{wave}", prediction_covariates(questionnaire,
                                                                                            "+ demographics"))
                  for wave in config.OUTCOME_WAVES]
        for result, outcome, covariates in cells:
            columns = list(dict.fromkeys(["score", outcome, "ambient", *covariates]))
            data = frame.reindex(columns=columns).astype(float).dropna()
            y, x, ambient = (data[c].to_numpy(float) for c in (outcome, "score", "ambient"))
            Z = data[[c for c in covariates if c != outcome]].to_numpy(float)
            within = {}
            for note_type, flag in NOTE_TYPES.items():
                m = ambient == flag
                within[note_type] = stats.partial_r(y[m], x[m], Z[m])
                rows.append(dict(questionnaire=questionnaire, result=result, note_type=note_type,
                                 **{k: within[note_type][k] for k in ("n", "r", "lo", "hi", "p")}))
            r = within["ambient AI"]["r"] - within["traditional"]["r"]
            row = dict(questionnaire=questionnaire, result=result, note_type="difference", n=len(y), r=r,
                       lo=np.nan, hi=np.nan, p=np.nan)
            if np.isfinite(r):
                shuffled = np.array([gap(y, x, Z, rng.permutation(ambient)) for _ in range(resamples)])
                row["p"] = float((1 + np.sum(np.abs(shuffled) >= abs(r))) / (resamples + 1))
                a, t = np.flatnonzero(ambient == 1), np.flatnonzero(ambient == 0)
                boot = []
                for _ in range(resamples):
                    idx = np.concatenate([rng.choice(a, len(a)), rng.choice(t, len(t))])
                    boot.append(gap(y[idx], x[idx], Z[idx], ambient[idx]))
                boot = np.array(boot)
                row["lo"], row["hi"] = (float(v) for v in np.nanpercentile(boot, [2.5, 97.5]))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("outputs", type=Path)
    a = ap.parse_args()
    tables = read_inputs(a.inputs, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    agreement, interactions = build(sample, tables)
    a.outputs.mkdir(parents=True, exist_ok=True)
    agreement.to_csv(a.outputs / "ambient_agreement.csv", index=False)
    interactions.to_csv(a.outputs / "ambient_interaction.csv", index=False)
    difference = differences(sample, tables)
    difference.to_csv(a.outputs / "ambient_difference.csv", index=False)
    print(agreement.round(3).to_string(index=False))
    print(interactions.round(3).to_string(index=False))
    print(difference.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
