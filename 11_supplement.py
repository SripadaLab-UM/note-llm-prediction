# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 11: supplementary analyses.

    python 11_supplement.py <input folder> <step 01 output folder> <output folder>

Each analysis gives partial r (agreement, prediction) and, by group, an interaction p.
Analysis sample, primary note version and item sum unless said.

Writes to the output folder:
    pansi_floor.csv      per sample, questionnaire and wave: partial r, share of outcomes at the floor, ordinal
                         partial Spearman (probability-scale residuals of ordered logits; score in up to 30 quantile
                         bins); for PANSI negative also the partial r without and with ideation at baseline and a
                         Tobit model censored at the floor (likelihood-ratio test of the score; analysis sample,
                         blank unless both fits converge)
    global_rating.csv    prediction by the item sum and by the global rating, both samples
    global_rating_bins.csv  Figure 2's bins and line for the global rating
    subgroups.csv        agreement, prediction and ideation AUC gain within age band, gender, race, Hispanic
                         ethnicity, education and care setting; interaction p per group variable
    setting_casemix.csv  case mix by care setting
    visit_type.csv       as subgroups.csv for the index visit's format (video or in person) and service, with the
                         interaction p also given care setting and care setting x score
    visit_casemix.csv    case mix by visit format and service, with each care setting's share
    rater_models.csv     per questionnaire: the r with the baseline survey of each rater model's item sum alone, of
                         the mean of the other models, and of the mean of all (the item sum), on the same people
    model_agreement.csv  per questionnaire and pair of rater models: r between their item sums, same people
"""
import argparse
import importlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize
from scipy import stats as sps
from sklearn.utils.parallel import Parallel, delayed

import config
import schema
import stats
from inputs import read_inputs
from scores import demographic_codes, item_sums, llm_scores

step06 = importlib.import_module("06_concurrent_validity")
step07 = importlib.import_module("07_prediction")
step08 = importlib.import_module("08_suicidal_ideation")

AGE_BANDS = [(18, 30, "18-29"), (30, 45, "30-44"), (45, 60, "45-59"), (60, np.inf, "60+")]   # low <= age < high
GROUPS = ["age band", "gender", "race", "hispanic", "education", "care setting"]
SERVICES = [("SOCIAL WORK", "Social work"), ("PERINATAL", "Perinatal"),
            ("DEPRESSION|DEPR|ANXIETY|BIPOLAR|PSYCHOSIS|ONCOLOGY", "Condition-focused clinic"),
            ("INITIAL CONSULT|FIRST APPOINTMENT", "Initial consultation (UHS)")]   # first match wins
GENERAL = "General (NP, behavioral, other)"
ORDINAL_BINS = 30                # quantile bins of the score in the ordinal model
INTERACTION = "interaction"
SETTING_ADJUSTED = "interaction, setting-adjusted"


# ---------- models ----------

def matrix(values, n: int) -> np.ndarray:
    """values as an n-row float matrix (n x 0 when empty)."""
    values = np.asarray(values, float)
    if values.size == 0:
        return np.zeros((n, 0))
    return values.reshape(n, -1) if values.ndim == 1 else values


def partial(y, x, Z) -> dict:
    """stats.partial_r, blank unless n > k + 5 (k = independent covariate columns)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    result = stats.partial_r(y, x, matrix(Z, len(y)))
    if len(y) <= result["k"] + 5:
        result = dict(r=np.nan, p=np.nan, lo=np.nan, hi=np.nan)
    return dict(n=len(y), **{k: result[k] for k in ("r", "lo", "hi", "p")})


def interaction_p(y, x, Z, M) -> float:
    """F test of x * M (x centered) added to y ~ Z + x + M (statsmodels compare_f_test)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    M = matrix(M, len(y))
    M = M[:, np.ptp(M, axis=0) > 0] if len(M) else M
    if M.shape[1] == 0:
        return np.nan
    Z = matrix(Z, len(y))
    design = lambda *parts: np.column_stack([np.ones(len(y)), stats.independent(np.column_stack(parts), len(y))])
    base = sm.OLS(y, design(Z, x, M)).fit()
    full = sm.OLS(y, design(Z, x, M, M * (x - x.mean())[:, None])).fit()
    if full.df_model <= base.df_model or full.df_resid <= 0:
        return np.nan
    return float(full.compare_f_test(base)[1])


def dummies(values: pd.Series) -> np.ndarray:
    """Indicator columns of a categorical series, the first level left out."""
    return pd.get_dummies(values).to_numpy(float)[:, 1:]


def tobit(y: np.ndarray, X: np.ndarray, floor: float):
    """Normal regression left-censored at the floor: log-likelihood, estimates and the optimizer result."""
    X = np.column_stack([np.ones(len(y)), X])
    censored = y <= floor

    def nll(theta):
        b, s = theta[:-1], np.exp(theta[-1])
        mu = X @ b
        ll = np.where(censored, sps.norm.logcdf((floor - mu) / s), sps.norm.logpdf((y - mu) / s) - np.log(s))
        return -ll.sum()

    start = np.append(np.linalg.lstsq(X, y, rcond=None)[0], np.log(y.std() + 1e-6))
    fit = optimize.minimize(nll, start, method="BFGS", options={"maxiter": 5000})
    return -fit.fun, fit.x, fit


def psr(v: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Probability-scale residuals of an ordered logit of v on Z: P(V < v) - P(V > v) (Liu et al. 2018)."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    levels = np.unique(v)
    codes = np.searchsorted(levels, v)
    D = stats.independent(Z, len(v))
    D = D - D.mean(axis=0)                                    # no implicit constant
    fit = OrderedModel(codes, D, distr="logit").fit(method="bfgs", disp=False, maxiter=5000)
    if not fit.mle_retvals.get("converged", False):
        raise ValueError("ordered logit did not converge")
    probabilities = fit.predict()
    below = np.array([probabilities[i, :codes[i]].sum() for i in range(len(v))])
    above = np.array([probabilities[i, codes[i] + 1:].sum() for i in range(len(v))])
    return below - above


def quantile_bins(v: np.ndarray, k: int = ORDINAL_BINS) -> np.ndarray:
    """v itself if it has at most k values, else up to k quantile bins with equal values in one bin."""
    if len(np.unique(v)) <= k:
        return v
    return pd.qcut(v, k, labels=False, duplicates="drop").astype(float)


# ---------- data ----------

@dataclass
class Study:
    sample: pd.DataFrame
    tables: dict
    people: pd.DataFrame        # analysis sample, demographic codes joined
    raw: pd.DataFrame           # the same people's answers as given
    llm: pd.DataFrame           # index-note scores at config.PRIMARY_VERSION


def prepare(sample: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> Study:
    people = sample[sample["analysis"]].merge(tables["participants"], on="person", how="left", validate="one_to_one")
    people = people.set_index("person")
    raw = people.copy()
    codes = demographic_codes(people)
    people = people.drop(columns=codes.columns, errors="ignore").join(codes)
    people["baseline_first"] = people["day_baseline"] < people["note_day"]
    llm = llm_scores(tables["llm_items"], tables["llm_global"])
    llm = llm[llm["version"] == config.PRIMARY_VERSION].merge(people[["visit"]].reset_index(), on=["person", "visit"])
    return Study(sample, tables, people, raw, llm)


def baseline(people: pd.DataFrame, questionnaire: str) -> pd.Series:
    """The questionnaire's baseline total; blank if the input has none."""
    name = f"{config.OWN_BASELINE[questionnaire]}_baseline"
    return people[name] if name in people else pd.Series(np.nan, index=people.index)


def score_of(study: Study, questionnaire: str, score: str = "item_sum") -> pd.Series:
    return study.llm[study.llm["questionnaire"] == questionnaire].set_index("person")[score]


def frames(study: Study, score: str = "item_sum", sample: str = "analysis", people: pd.DataFrame | None = None):
    """{(questionnaire, wave): (complete rows of score, outcome and covariates, covariate names)}; step 07's
    "+ demographics" covariates."""
    people = study.people if people is None else people
    if sample != "analysis":
        people = people[people["baseline_first"].fillna(False).astype(bool)]
    out = {}
    for questionnaire in schema.QUESTIONNAIRES:
        values = score_of(study, questionnaire, score)
        covariates = step07.covariates(questionnaire, "+ demographics")
        for wave in config.OUTCOME_WAVES:
            outcome = f"{config.OWN_BASELINE[questionnaire]}_{wave}"
            frame = people.assign(score=values.reindex(people.index),
                                  outcome=people[outcome] if outcome in people else np.nan)
            out[(questionnaire, wave)] = (frame.reindex(columns=["score", "outcome", *covariates]).astype(float)
                                          .dropna(), covariates)
    return out


def agreement(study: Study, people: pd.DataFrame) -> dict:
    """{questionnaire: plain r and partial r given DEMOGRAPHICS} within these people."""
    out = {}
    for questionnaire in schema.QUESTIONNAIRES:
        own = baseline(people, questionnaire)
        frame = pd.concat([score_of(study, questionnaire).reindex(people.index).rename("score"), own.rename("own"),
                           people[config.DEMOGRAPHICS]], axis=1).astype(float)
        plain = frame[["score", "own"]].dropna()
        adjusted = frame.dropna()
        result = partial(plain["own"], plain["score"], np.empty((len(plain), 0)))
        result.update({f"{k}_adjusted": v for k, v in partial(adjusted["own"], adjusted["score"],
                                                              adjusted[config.DEMOGRAPHICS]).items()})
        out[questionnaire] = result
    return out


# ---------- rater models ----------

def model_scores(study: Study, questionnaire: str) -> pd.DataFrame:
    """Each config.RATER_MODELS item sum (columns) for the analysis sample's index notes at the primary version,
    only for people every model scored: the people the item sum covers."""
    items = study.tables["llm_items"]
    items = items[(items["version"] == config.PRIMARY_VERSION) & (items["questionnaire"] == questionnaire)
                  & items["model"].isin(config.RATER_MODELS)]
    sums = item_sums(items).merge(study.people[["visit"]].reset_index(), on=["person", "visit"])
    wide = sums.pivot_table(index="person", columns="model", values="score", aggfunc="first")
    return wide.reindex(columns=config.RATER_MODELS).dropna()


def rater_models(study: Study) -> pd.DataFrame:
    """Agreement (Pearson r with the baseline survey, step 06's plain r) of each model alone, of the mean of the
    other models, and of the mean of all; one set of people per questionnaire."""
    rows = []
    for questionnaire in schema.QUESTIONNAIRES:
        own = baseline(study.people, questionnaire)
        wide = model_scores(study, questionnaire)
        wide = wide[own.reindex(wide.index).notna()]
        y = own.reindex(wide.index)
        scores = {("all", "mean of all"): wide.mean(axis=1)}
        for model in config.RATER_MODELS:
            scores[("alone", model)] = wide[model]
            scores[("without", model)] = wide.drop(columns=model).mean(axis=1)
        for (score, model), x in scores.items():
            result = partial(y, x, np.empty((len(y), 0))) if len(y) else dict(n=0, r=np.nan, lo=np.nan, hi=np.nan,
                                                                               p=np.nan)
            rows.append(dict(questionnaire=questionnaire, score=score, model=model, **result))
    return pd.DataFrame(rows)


def model_agreement(study: Study) -> pd.DataFrame:
    """Pearson r between each pair of rater models' item sums, on the people rater_models uses."""
    rows = []
    for questionnaire in schema.QUESTIONNAIRES:
        own = baseline(study.people, questionnaire)
        wide = model_scores(study, questionnaire)
        wide = wide[own.reindex(wide.index).notna()]
        for i, first_model in enumerate(config.RATER_MODELS):
            for second_model in config.RATER_MODELS[i + 1:]:
                pair = wide[[first_model, second_model]]
                r = pair.corr().iloc[0, 1] if len(pair) > 2 else np.nan
                rows.append(dict(questionnaire=questionnaire, model_a=first_model, model_b=second_model,
                                 n=len(pair), r=r))
    return pd.DataFrame(rows)


# ---------- PANSI negative floor ----------

def converged(fit) -> bool:
    """BFGS stopped at an optimum (a stop for precision loss near one counts)."""
    return bool(fit.success or "precision loss" in str(fit.message))


def pansi_floor(study: Study) -> pd.DataFrame:
    """Tobit for the analysis sample only."""
    rows = []
    blank = {f"{k}_{label}": np.nan for label in ("no_ideation", "ideation") for k in ("n", "r", "p")}
    blank.update(tobit_statistic=np.nan, tobit_p=np.nan, tobit_coef=np.nan, tobit_coef_per_sd=np.nan,
                 tobit_converged=np.nan)
    for sample in ("analysis", "baseline before the note"):
        for (questionnaire, wave), (frame, covariates) in frames(study, sample=sample).items():
            y, x, Z = frame["outcome"].to_numpy(), frame["score"].to_numpy(), frame[covariates].to_numpy()
            measure = config.OWN_BASELINE[questionnaire]
            floor = schema.MEASURES[measure][0]
            row = dict(sample=sample, questionnaire=questionnaire, wave=wave, **partial(y, x, Z),
                       share_at_floor=float(np.mean(y == floor)) if len(y) else np.nan, ordinal_spearman=np.nan,
                       **blank)
            columns = stats.independent(Z, len(y)).shape[1]
            if len(y) > columns + 5:
                try:
                    row["ordinal_spearman"] = float(np.corrcoef(psr(quantile_bins(x), Z), psr(y, Z))[0, 1])
                except (np.linalg.LinAlgError, ValueError):
                    pass                                        # an ordered logit not fitted stays blank
            if questionnaire == "pansi_neg" and len(y) > columns + 5:
                own = frame[f"{measure}_baseline"].to_numpy()
                for label, chosen in (("no_ideation", own <= floor), ("ideation", own > floor)):
                    result = partial(y[chosen], x[chosen], Z[chosen])
                    row.update({f"{k}_{label}": result[k] for k in ("n", "r", "p")})
                if sample != "analysis":
                    rows.append(row)
                    continue
                without, _, null_fit = tobit(y, Z, floor)
                with_score, estimates, fit = tobit(y, np.column_stack([Z, x]), floor)
                statistic = 2 * (with_score - without)
                row["tobit_converged"] = int(converged(fit) and converged(null_fit) and statistic >= 0)
                if row["tobit_converged"]:
                    row.update(tobit_statistic=float(statistic), tobit_p=float(sps.chi2.sf(statistic, 1)),
                               tobit_coef=float(estimates[-2]), tobit_coef_per_sd=float(estimates[-2] * x.std()))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- global rating ----------

def global_rating(study: Study) -> pd.DataFrame:
    rows = []
    for score, label in step06.SCORES.items():
        for sample in ("analysis", "baseline before the note"):
            for (questionnaire, wave), (frame, covariates) in frames(study, score=score, sample=sample).items():
                rows.append(dict(score=label, sample=sample, questionnaire=questionnaire, wave=wave,
                                 **partial(frame["outcome"], frame["score"], frame[covariates])))
    return pd.DataFrame(rows)


# ---------- groups ----------

def group_labels(study: Study) -> pd.DataFrame:
    raw = study.raw
    labels = pd.DataFrame(index=raw.index)
    age = pd.to_numeric(raw["age"], errors="coerce")
    labels["age band"] = pd.Series(pd.NA, index=raw.index, dtype=object)
    for low, high, label in AGE_BANDS:
        labels.loc[(age >= low) & (age < high), "age band"] = label
    for name in ("gender", "race", "hispanic", "education"):
        labels[name] = raw[name].astype("string").str.strip().astype(object)
    labels["care setting"] = raw["department_type"].astype("string").str.strip().astype(object)
    return labels.replace({"": pd.NA})


def visit_labels(visit_type: pd.Series) -> pd.DataFrame:
    """Index visit's scheduling label -> format (video or in person; phone left out) and service."""
    text = visit_type.astype("string").str.upper().str.strip()
    out = pd.DataFrame(index=text.index)
    form = pd.Series(np.where(text.str.contains("VIDEO", na=False), "Video", "In person"), index=text.index,
                     dtype=object)
    form[text.str.contains("PHONE", na=False) | text.isna()] = pd.NA
    out["visit format"] = form
    service = pd.Series(GENERAL, index=text.index, dtype=object)
    for pattern, name in reversed(SERVICES):
        service[text.str.contains(pattern, na=False, regex=True)] = name
    service[text.isna()] = pd.NA
    out["service"] = service
    return out


def estimable(study: Study, labels: pd.Series) -> dict:
    """Groups with a prediction estimate: per (questionnaire, wave), and per questionnaire at either wave."""
    out = {}
    for (questionnaire, wave), (frame, covariates) in frames(study).items():
        y, x, Z = frame["outcome"].to_numpy(), frame["score"].to_numpy(), frame[covariates].to_numpy()
        group = labels.reindex(frame.index)
        out[(questionnaire, wave)] = {level for level in group.dropna().unique()
                                      if np.isfinite(partial(*(v[(group == level).to_numpy()] for v in (y, x, Z)))["r"])}
        out[questionnaire] = out.get(questionnaire, set()) | out[(questionnaire, wave)]
    return out


def by_group(study: Study, name: str, labels: pd.Series) -> list[dict]:
    """Agreement and prediction within each group, and the interaction p (F test of the score x group terms added to
    the model) over the groups with a prediction estimate at that wave (for agreement, at either wave)."""
    rows = []
    keep = estimable(study, labels)
    for level in labels.dropna().unique():
        people = study.people.loc[study.people.index.intersection(labels.index[labels == level])]
        for questionnaire, result in agreement(study, people).items():
            rows.append(dict(moderator=name, level=level, result="agreement", questionnaire=questionnaire,
                             wave="baseline", **result))
    for questionnaire in schema.QUESTIONNAIRES:
        y = baseline(study.people, questionnaire)
        x = score_of(study, questionnaire).reindex(study.people.index)
        group = labels.reindex(study.people.index)
        group = group.where(group.isin(keep[questionnaire]))
        demographics = study.people[config.DEMOGRAPHICS].astype(float)
        ok = (x.notna() & y.notna() & group.notna()).to_numpy()
        adjusted = ok & demographics.notna().all(axis=1).to_numpy()
        rows.append(dict(moderator=name, level=INTERACTION, result="agreement", questionnaire=questionnaire,
                         wave="baseline", n=int(ok.sum()), groups=int(group[ok].nunique()),
                         p=interaction_p(y[ok], x[ok], np.empty((int(ok.sum()), 0)), dummies(group[ok])),
                         n_adjusted=int(adjusted.sum()),
                         p_adjusted=interaction_p(y[adjusted], x[adjusted], demographics[adjusted],
                                                  dummies(group[adjusted]))))
    for (questionnaire, wave), (frame, covariates) in frames(study).items():
        y, x, Z = frame["outcome"].to_numpy(), frame["score"].to_numpy(), frame[covariates].to_numpy()
        group = labels.reindex(frame.index)
        for level in group.dropna().unique():
            chosen = (group == level).to_numpy()
            rows.append(dict(moderator=name, level=level, result="prediction", questionnaire=questionnaire,
                             wave=wave, **partial(y[chosen], x[chosen], Z[chosen])))
        group = group.where(group.isin(keep[(questionnaire, wave)]))
        ok = group.notna().to_numpy()
        rows.append(dict(moderator=name, level=INTERACTION, result="prediction", questionnaire=questionnaire,
                         wave=wave, n=int(ok.sum()), groups=int(group[ok].nunique()),
                         p=interaction_p(y[ok], x[ok], Z[ok], dummies(group[ok]))))
    return rows


def auc_gain(study: Study, people: pd.Index) -> dict:
    """Step 08's cross-validated AUC gain (everyone), point estimate only, within these people."""
    chosen = study.sample[study.sample["person"].isin(people) | ~study.sample["analysis"]]
    out = {}
    for group, wave, without, with_score, y in step08.cells(chosen, study.tables):
        if group != "all":
            continue
        if min(y.sum(), len(y) - y.sum()) < step08.fewest():
            out[wave] = dict(n=len(y), events=int(y.sum()), auc_gain=np.nan)
            continue
        seeds = range(config.SEED, config.SEED + config.CV_REPEATS)
        auc = Parallel(n_jobs=config.JOBS)(delayed(stats.cv_auc)(X, y, seed) for X in (without, with_score)
                                           for seed in seeds)
        out[wave] = dict(n=len(y), events=int(y.sum()),
                         auc_gain=float(np.mean(auc[len(seeds):]) - np.mean(auc[:len(seeds)])))
    return out


def subgroups(study: Study) -> pd.DataFrame:
    labels = group_labels(study)
    rows = []
    for name in GROUPS:
        rows += by_group(study, name, labels[name])
        for level in labels[name].dropna().unique():
            for wave, result in auc_gain(study, labels.index[labels[name] == level]).items():
                rows.append(dict(moderator=name, level=level, result="ideation auc gain", questionnaire="pansi_neg",
                                 wave=wave, **result))
    return pd.DataFrame(rows)


def setting_adjusted(study: Study, name: str, labels: pd.Series) -> list[dict]:
    """Interaction p of score x group with care setting and care setting x score in the null model."""
    setting = group_labels(study)["care setting"]
    keep = estimable(study, labels)
    rows = []

    def test(y, x, Z, group, levels):
        group = group.where(group.isin(levels))
        ok = (group.notna() & setting.reindex(group.index).notna()).to_numpy()
        S = dummies(setting.reindex(group.index)[ok])
        xs = np.asarray(x, float)[ok]
        Zs = np.column_stack([matrix(Z, len(ok))[ok], matrix(S, int(ok.sum())),
                              matrix(S, int(ok.sum())) * (xs - xs.mean())[:, None]])
        return dict(n=int(ok.sum()), groups=int(group[ok].nunique()),
                    p=interaction_p(np.asarray(y, float)[ok], xs, Zs, dummies(group[ok])))

    for questionnaire in schema.QUESTIONNAIRES:
        y = baseline(study.people, questionnaire)
        x = score_of(study, questionnaire).reindex(study.people.index)
        ok = x.notna() & y.notna()
        demographics = study.people[config.DEMOGRAPHICS].astype(float)
        adjusted = ok & demographics.notna().all(axis=1)
        plain = test(y[ok], x[ok], np.empty((int(ok.sum()), 0)), labels.reindex(y.index[ok]), keep[questionnaire])
        given = test(y[adjusted], x[adjusted], demographics[adjusted], labels.reindex(y.index[adjusted]),
                     keep[questionnaire])
        rows.append(dict(moderator=name, level=SETTING_ADJUSTED, result="agreement", questionnaire=questionnaire,
                         wave="baseline", **plain, n_adjusted=given["n"], p_adjusted=given["p"]))
    for (questionnaire, wave), (frame, covariates) in frames(study).items():
        rows.append(dict(moderator=name, level=SETTING_ADJUSTED, result="prediction", questionnaire=questionnaire,
                         wave=wave, **test(frame["outcome"], frame["score"], frame[covariates],
                                           labels.reindex(frame.index), keep[(questionnaire, wave)])))
    return rows


def visit_type(study: Study) -> pd.DataFrame:
    labels = visit_labels(study.raw["visit_type"])
    rows = []
    for name in labels.columns:
        rows += by_group(study, name, labels[name])
        rows += setting_adjusted(study, name, labels[name])
    return pd.DataFrame(rows)


# ---------- case mix ----------

def casemix(study: Study, groups: pd.Series, everyone: str, settings: bool = False) -> pd.DataFrame:
    """One row per group and measure: value (mean, share or median, as the measure says), sd for means, and n with
    the value. settings: each care setting's share too."""
    people, raw = study.people, study.raw
    groups = groups.reindex(people.index)
    measures = {"age, mean": ("mean", pd.to_numeric(raw["age"], errors="coerce")),
                "female, share": ("mean", people["female"]),
                "note words, median": ("median", pd.to_numeric(people["words"], errors="coerce"))}
    if settings:
        setting = group_labels(study)["care setting"]
        for level in sorted(setting.dropna().unique()):
            measures[f"setting {level}, share"] = ("mean", (setting == level).astype(float).where(setting.notna()))
    measures["ambient note, share"] = ("mean", pd.to_numeric(people["ambient"], errors="coerce"))
    for questionnaire in schema.QUESTIONNAIRES:
        measure = config.OWN_BASELINE[questionnaire]
        values = baseline(people, questionnaire)
        measures[f"{questionnaire} baseline, mean"] = ("mean", values)
        if questionnaire == "pansi_neg":
            at_floor = (values <= schema.MEASURES[measure][0]).astype(float).where(values.notna())
            measures[f"{questionnaire} baseline at floor, share"] = ("mean", at_floor)
    for wave in config.OUTCOME_WAVES:
        measures[f"days note to {wave}, median"] = ("median", people[f"day_{wave}"] - people["note_day"])
        answered = people[f"{config.OWN_BASELINE['phq9']}_{wave}"].notna().astype(float)
        measures[f"{wave} phq9 answered, share"] = ("mean", answered)
    rows = []
    for level in [everyone, *sorted(groups.dropna().unique())]:
        chosen = groups.notna() if level == everyone else groups == level
        rows.append(dict(group=level, measure="participants", value=float(chosen.sum()), sd=np.nan,
                         n=int(chosen.sum())))
        for name, (how, values) in measures.items():
            values = pd.to_numeric(values.reindex(people.index)[chosen], errors="coerce").dropna()
            rows.append(dict(group=level, measure=name, n=len(values),
                             value=float(getattr(values, how)()) if len(values) else np.nan,
                             sd=float(values.std()) if how == "mean" and len(values) > 1 else np.nan))
    return pd.DataFrame(rows)


def setting_casemix(study: Study) -> pd.DataFrame:
    return casemix(study, group_labels(study)["care setting"], "all settings").rename(columns={"group": "setting"})


def visit_casemix(study: Study) -> pd.DataFrame:
    labels = visit_labels(study.raw["visit_type"])
    return pd.concat([casemix(study, labels[name], "all", settings=True).assign(moderator=name)
                      for name in labels.columns])[["moderator", "group", "measure", "value", "sd", "n"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step01", type=Path)
    ap.add_argument("outputs", type=Path)
    a = ap.parse_args()
    tables = read_inputs(a.inputs, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(a.step01 / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    study = prepare(sample, tables)
    a.outputs.mkdir(parents=True, exist_ok=True)
    results = {"pansi_floor": lambda: pansi_floor(study), "global_rating": lambda: global_rating(study),
               "global_rating_bins": lambda: step06.bins(sample, tables, "global"),
               "subgroups": lambda: subgroups(study), "setting_casemix": lambda: setting_casemix(study),
               "visit_type": lambda: visit_type(study), "visit_casemix": lambda: visit_casemix(study),
               "rater_models": lambda: rater_models(study), "model_agreement": lambda: model_agreement(study)}
    for name, make in results.items():
        make().to_csv(a.outputs / f"{name}.csv", index=False)
        print(name, flush=True)


if __name__ == "__main__":
    main()
