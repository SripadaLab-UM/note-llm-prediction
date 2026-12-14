# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 12: supplementary figures and tables from steps 06 and 11.

    python 12_supplement_figures.py <step outputs folder> <results folder>

Each figure is written as PNG (300 dpi) and PDF with the values it plots in <name>_data.csv; each table as PNG and PDF
with its cells in <name>_data.csv. Items whose step 11 output is missing are skipped.
    supplement_floor                 partial r beside the ordinal partial Spearman
    supplement_floor_tobit           PANSI negative: Tobit model censored at the floor
    supplement_floor_split           PANSI negative: partial r without and with ideation at baseline
    supplement_global                Figure 2 for the global rating
    supplement_global_table          agreement and prediction, global rating and item sum
    supplement_subgroups             prediction within each group
    supplement_subgroups_interaction interaction p per group variable
    supplement_subgroups_agreement   agreement within each group
    supplement_setting               agreement and prediction by care setting
    supplement_setting_casemix       case mix by care setting
    supplement_visit_format          agreement and prediction by visit format
    supplement_visit_service         agreement and prediction by service
    supplement_visit_casemix         case mix by visit format and service
    supplement_models                agreement of each rater model alone, the other models' mean and the item sum
    supplement_model_agreement       r between each pair of rater models' item sums
"""
import argparse
import importlib
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import schema
import style

figures = importlib.import_module("10_figures")
supplement = importlib.import_module("11_supplement")
QUESTIONNAIRES, WAVES, SUB = figures.QUESTIONNAIRES, figures.WAVES, figures.SUB
SHORT = {"phq9": "PHQ-9", "gad7": "GAD-7", "pcl5": "PCL-5", "pansi_neg": "PANSI−"}
DASH = "–"
MODERATORS = {"age band": "Age", "gender": "Gender", "race": "Race", "hispanic": "Hispanic ethnicity",
              "education": "Education"}
LEVELS = {"yes": "Hispanic", "no": "Not Hispanic", "Some college credit, no degree": "Some college, no degree",
          "High school graduate or GED": "High school or GED", "Black or African American": "Black",
          "Trade/technical/vocational training": "Trade or vocational",
          "Less than a high school diploma": "Less than high school",
          "Genderqueer/Gender non-conforming": "Genderqueer", "Multiple Races": "Multiple races",
          "Middle Eastern or North African": "Middle Eastern or N. African",
          "American Indian/Alaska Native": "American Indian or AN", "Trans male/Trans man": "Trans man",
          "Trans female/Trans woman": "Trans woman", supplement.GENERAL: "General"}
SERVICE_ORDER = [supplement.GENERAL, "Condition-focused clinic", "Perinatal", "Social work",
                 "Initial consultation (UHS)"]
MEASURES = {"participants": "Participants, n", "age, mean": "Age, mean (SD)", "female, share": "Female, %",
            "note words, median": "Note words, median", "ambient note, share": "Ambient note, %",
            "phq9 baseline, mean": "PHQ-9, mean (SD)", "gad7 baseline, mean": "GAD-7, mean (SD)",
            "pcl5 baseline, mean": "PCL-5, mean (SD)", "pansi_neg baseline, mean": "PANSI−, mean (SD)",
            "pansi_neg baseline at floor, share": "PANSI− at floor, %",
            "days note to week6, median": "Days, note to week 6, median",
            "week6 phq9 answered, share": "Answered week 6, %",
            "days note to week18, median": "Days, note to week 18, median",
            "week18 phq9 answered, share": "Answered week 18, %"}
INTERACTIONS = (supplement.INTERACTION, supplement.SETTING_ADJUSTED)
WAVE_MARKS = (("week6", SUB[0], True), ("week18", SUB[1], False))   # filled week 6 above, open week 18 below


def setting_name(level: str) -> str:
    names = {k.lower(): v for k, v in figures.SETTINGS.items()}
    return names.get(str(level).lower(), level)


def x_range(values: pd.Series, low: float, high: float) -> tuple[float, float]:
    values = values.dropna()
    if not len(values):
        return low, high
    return min(low, np.floor(values.min() * 10) / 10), max(high, np.ceil(values.max() * 10) / 10)


def agreement_as_partial(table: pd.DataFrame) -> pd.DataFrame:
    """Agreement rows with the partial r given DEMOGRAPHICS (and the interaction p with them) in r, lo, hi, n, p."""
    table = table.copy()
    rows = table["result"] == "agreement"
    for key in ("r", "lo", "hi", "n", "p"):
        if f"{key}_adjusted" in table:
            table.loc[rows, key] = table.loc[rows, f"{key}_adjusted"]
    return table


# ---------- rater models ----------

def models(table: pd.DataFrame, results: Path) -> None:
    """Per questionnaire, a row per rater model (alone, with the mean of the other models below it) and the item sum
    (mean of all models) at the bottom, as r with the baseline survey and 95% CI."""
    qs = [q for q in QUESTIONNAIRES if q in set(table["questionnaire"])]
    names = list(dict.fromkeys(table.loc[table["score"] == "alone", "model"]))
    rows = [*names, "Mean of all"]
    fig, axes = plt.subplots(1, len(qs), figsize=style.size("full", 0.62), sharey=True, squeeze=False)
    axes = axes[0]
    low, high = x_range(table[["lo", "hi"]].stack(), 0, 0.6)
    for ax, q in zip(axes, qs):
        data = table[table["questionnaire"] == q]
        get = lambda score, model: data[(data["score"] == score) & (data["model"] == model)].iloc[0]
        for k, model in enumerate(names):
            y = len(rows) - 1 - k
            alone, other = get("alone", model), get("without", model)
            ax.plot([alone["lo"], alone["hi"]], [y + 0.12] * 2, color=style.LLM, lw=1.2)
            ax.plot(alone["r"], y + 0.12, "o", color=style.LLM, zorder=4)
            ax.plot(other["r"], y - 0.2, "o", mfc="white", mec=style.SURVEY, mew=1.2, ms=5, zorder=4)
        everyone = get("all", "mean of all")
        ax.plot([everyone["lo"], everyone["hi"]], [0, 0], color=style.INK, lw=1.6)
        ax.plot(everyone["r"], 0, "D", color=style.INK, zorder=4)
        ax.axvline(everyone["r"], color=style.GRID, lw=1, zorder=0)
        ax.axhline(0.5, color=figures.SEPARATOR, lw=0.8)
        ax.set_xlim(low, high)
        style.r_ticks(ax, low, high, 0.1 if high - low <= 0.5 else 0.2)
        ax.set_xlim(low, high)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(range(len(rows)), list(reversed(rows)))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{figures.wrap(QUESTIONNAIRES[q])}\nn={int(everyone['n']):,}", pad=8)
    fig.supxlabel("Correlation with the baseline survey", fontsize=style.SIZE["label"])
    fig.legend(handles=[Line2D([], [], color=style.LLM, marker="o", label="Model alone (95% CI)"),
                        Line2D([], [], marker="o", mfc="white", mec=style.SURVEY, mew=1.2, lw=0,
                               label="Mean of the other models"),
                        Line2D([], [], color=style.INK, marker="D", label="Mean of all (item sum)")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout(w_pad=1.5)
    figures.save(fig, table, results, "supplement_models")


def model_agreement(table: pd.DataFrame, results: Path) -> None:
    """Per questionnaire, the lower triangle of r between the rater models' item sums."""
    qs = [q for q in QUESTIONNAIRES if q in set(table["questionnaire"])]
    names = list(dict.fromkeys([*table["model_a"], *table["model_b"]]))
    short = [n.removeprefix("gpt-") for n in names]
    fig, axes = plt.subplots(1, len(qs), figsize=style.size("full", 0.42), squeeze=False)
    axes = axes[0]
    k = len(names)
    for ax, q in zip(axes, qs):
        grid = np.full((k, k), np.nan)
        for _, row in table[table["questionnaire"] == q].iterrows():
            i, j = names.index(row["model_b"]), names.index(row["model_a"])
            grid[max(i, j), min(i, j)] = row["r"]
        ax.imshow(grid, cmap="Blues", vmin=0.4, vmax=1)
        for i in range(k):
            for j in range(i):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, style.r(grid[i, j]), ha="center", va="center", fontsize=style.SIZE["note"] - 2,
                            color="white" if grid[i, j] > 0.8 else style.INK)
        ax.set_xticks(range(k - 1), short[:-1], rotation=60, ha="right", fontsize=style.SIZE["note"] - 2)
        ax.set_yticks(range(1, k), short[1:], fontsize=style.SIZE["note"] - 2)
        ax.set_xlim(-0.5, k - 1.5)
        ax.set_ylim(k - 0.5, 0.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        n = table.loc[table["questionnaire"] == q, "n"]
        ax.set_title(f"{figures.wrap(QUESTIONNAIRES[q])}\nn={int(n.max()):,}" if len(n) else QUESTIONNAIRES[q],
                     fontsize=style.SIZE["note"])
    fig.tight_layout(w_pad=1.0)
    figures.save(fig, table, results, "supplement_model_agreement")


# ---------- PANSI negative floor ----------

def floor(table: pd.DataFrame, results: Path) -> None:
    data = table[table["sample"] == "analysis"]
    qs = list(QUESTIONNAIRES)
    fig, axes = plt.subplots(1, len(WAVES), figsize=style.size("full", 0.45), sharey=True)
    low, high = x_range(pd.concat([data["r"], data["ordinal_spearman"]]), -0.05, 0.35)
    for ax, (wave, head) in zip(axes, WAVES.items()):
        for k, q in enumerate(qs):
            row = data[(data["questionnaire"] == q) & (data["wave"] == wave)]
            if not len(row):
                continue
            row, y = row.iloc[0], len(qs) - 1 - k
            ax.plot([row["r"], row["ordinal_spearman"]], [y, y], color=style.LLM, lw=1.2, alpha=0.5)
            ax.plot(row["r"], y, "o", color=style.LLM, zorder=4)
            ax.plot(row["ordinal_spearman"], y, "D", mfc="white", mec=style.LLM, mew=1.6, ms=6, zorder=3)
            ax.text(1.0, y, f"n={int(row['n']):,}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=style.SIZE["note"])
        style.zero_line(ax, axis="x")
        ax.set_xlim(low, high)
        style.r_ticks(ax, low, high, 0.1 if high - low <= 0.8 else 0.2)
        ax.set_xlim(low, high)
        ax.set_ylim(-0.6, len(qs) - 0.4)
        ax.set_yticks(range(len(qs)), [figures.wrap(QUESTIONNAIRES[q]) for q in reversed(qs)])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(head, pad=10)
        ax.set_xlabel("Partial correlation")
    fig.legend(handles=[Line2D([], [], color=style.LLM, marker="o", lw=0, label="Partial r"),
                        Line2D([], [], color=style.LLM, marker="D", mfc="white", mew=1.6, lw=0,
                               label="Ordinal partial Spearman")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(w_pad=3)
    for ax in axes:
        style.sublabel(fig, ax.xaxis.label, style.CONTROLS)
    figures.save(fig, data, results, "supplement_floor")

    pansi = table[table["questionnaire"] == "pansi_neg"]
    samples = {"analysis": "All", "baseline before the note": "Baseline survey before note"}
    name = lambda row: f"{samples[row['sample']]}, {WAVES[row['wave']].lower()}"
    rows = [[name(r), f"{int(r['n']):,}", f"{r['tobit_coef_per_sd']:.2f}", f"{r['tobit_statistic']:.1f}",
             style.p(r["tobit_p"])] for _, r in pansi[pansi["tobit_p"].notna()].iterrows()]
    style.table(rows, ["Suicidal ideation (PANSI−)", "n", "LLM coefficient\nper SD", "LR χ²", "p"],
                results / "supplement_floor_tobit", widths=[0.40, 0.12, 0.2, 0.14, 0.14])
    count = lambda v: DASH if pd.isna(v) else f"{int(v):,}"
    rows = [[name(r), f"{style.r(r['r_no_ideation'])} ({style.p(r['p_no_ideation'])})", count(r["n_no_ideation"]),
             f"{style.r(r['r_ideation'])} ({style.p(r['p_ideation'])})", count(r["n_ideation"])]
            for _, r in pansi[pansi["n_no_ideation"].notna()].iterrows()]
    style.table(rows, ["Suicidal ideation (PANSI−)", "No ideation\npartial r (p)", "n", "Ideation\npartial r (p)",
                       "n"], results / "supplement_floor_split", widths=[0.40, 0.17, 0.13, 0.17, 0.13])


# ---------- global rating ----------

def global_rating(prediction: pd.DataFrame, bins: pd.DataFrame, concurrent: pd.DataFrame | None,
                  results: Path) -> None:
    primary = (concurrent[concurrent["version"] == figures.config.PRIMARY_VERSION] if concurrent is not None
               else None)
    fig, axes = plt.subplots(2, 2, figsize=style.size("full", 0.92))
    for ax, (q, title) in zip(axes.ravel(), QUESTIONNAIRES.items()):
        rows = bins[bins["questionnaire"] == q]
        low = schema.MEASURES[figures.config.OWN_BASELINE[q]][0]
        top = 1.05 * max(rows["self_report"].max(), rows["llm_hi"].max()) if len(rows) else 1
        if len(rows):
            fit = rows.iloc[0]
            x0, x1 = rows["self_report"].min(), rows["self_report"].max()
            ax.plot([x0, x1], [fit["fit_intercept"] + fit["fit_slope"] * x0,
                               fit["fit_intercept"] + fit["fit_slope"] * x1], color=style.LLM, lw=1.4, zorder=2)
            ax.errorbar(rows["self_report"], rows["llm"], yerr=[rows["llm"] - rows["llm_lo"],
                                                                rows["llm_hi"] - rows["llm"]],
                        fmt="o", color=style.LLM, zorder=3)
        figures.scatter_panel(ax, q, title, low, top, primary, score="global rating")
    fig.supxlabel("Baseline survey", fontsize=style.SIZE["label"], fontweight="bold")
    fig.supylabel("LLM global rating", fontsize=style.SIZE["label"], fontweight="bold")
    fig.tight_layout(h_pad=1.5, w_pad=2)
    figures.save(fig, bins, results, "supplement_global")

    scores = {"global rating": "Global rating", "item sum": "Item sum"}
    rows, bold = [], set()
    cell = lambda frame, s, r, p, n: [f"{style.r(frame.loc[s, r])} ({style.p(frame.loc[s, p])})",
                                       f"{int(frame.loc[s, n]):,}"]
    for q, title in QUESTIONNAIRES.items():
        bold.add(len(rows))
        rows.append([title, "", "", "", ""])
        if primary is not None:
            c = primary[primary["questionnaire"] == q].set_index("score")
            if set(scores) <= set(c.index):
                rows.append(["   Agreement, r (p)", *[v for s in scores for v in cell(c, s, "r", "p", "n")]])
                rows.append(["   Agreement, partial r (p)",
                             *[v for s in scores for v in cell(c, s, "r_adjusted", "p_adjusted", "n_adjusted")]])
        for wave, head in WAVES.items():
            p = prediction[(prediction["sample"] == "analysis") & (prediction["questionnaire"] == q)
                           & (prediction["wave"] == wave)].set_index("score")
            if set(scores) <= set(p.index):
                rows.append([f"   {head}, partial r (p)", *[v for s in scores for v in cell(p, s, "r", "p", "n")]])
    style.table(rows, ["", "Global rating", "n", "Item sum", "n"], results / "supplement_global_table",
                widths=[0.36, 0.2, 0.12, 0.2, 0.12], bold=bold)


# ---------- subgroups ----------

def kept(prediction: pd.DataFrame, moderator: str) -> list:
    """Levels with a prediction estimate, in a fixed order."""
    rows = prediction[(prediction["moderator"] == moderator) & ~prediction["level"].isin(INTERACTIONS)]
    levels = [lv for lv in rows["level"].unique() if rows.loc[rows["level"] == lv, "r"].notna().any()]
    if moderator == "age band":
        return sorted(levels)
    if moderator == "education":
        order = [lv for lv in figures.EDUCATION if lv in levels]
        return order + [lv for lv in levels if lv not in order]
    if moderator == "hispanic":
        return [lv for lv in ("yes", "no") if lv in levels] + [lv for lv in levels if lv not in ("yes", "no")]
    size = lambda lv: rows[(rows["level"] == lv) & (rows["wave"] == "week6")]["n"].max()
    return sorted(levels, key=lambda lv: -size(lv))


def subgroups(table: pd.DataFrame, results: Path) -> None:
    table = agreement_as_partial(table)
    groups = table[table["moderator"].isin(MODERATORS)]
    prediction = groups[groups["result"] == "prediction"]
    rows = []
    for moderator in MODERATORS:
        rows.append((moderator, None))
        rows += [(moderator, lv) for lv in kept(prediction, moderator)]
    Y = {row: len(rows) - 1 - i for i, row in enumerate(rows)}
    fig, axes = plt.subplots(1, len(QUESTIONNAIRES), figsize=style.size("full", 1.2), sharey=True)
    drawn = []
    for ax, (q, title) in zip(axes, QUESTIONNAIRES.items()):
        for (moderator, level), y in Y.items():
            if level is None:
                if y < len(rows) - 1:
                    ax.axhline(y + 0.5, color=figures.SEPARATOR, lw=0.6, zorder=0)
                continue
            for wave, dy, filled in WAVE_MARKS:
                r = prediction[(prediction["moderator"] == moderator) & (prediction["level"] == level)
                               & (prediction["questionnaire"] == q) & (prediction["wave"] == wave)]
                if not len(r) or not np.isfinite(r[["r", "lo", "hi"]].iloc[0].astype(float)).all():
                    continue
                r = r.iloc[0]
                ax.plot([max(r["lo"], -1), min(r["hi"], 1)], [y + dy] * 2, color=style.LLM, lw=1.1)
                ax.plot(r["r"], y + dy, "o", ms=4.5, color=style.LLM, mfc=style.LLM if filled else "white", mew=1.1,
                        zorder=3)
                drawn.append(r)
        style.zero_line(ax, axis="x")
        ax.set_xlim(-1, 1)
        style.r_ticks(ax, -0.5, 0.5, 0.5)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(figures.wrap(QUESTIONNAIRES[q]), fontsize=style.SIZE["label"])
    labels = []
    for moderator, level in rows:
        if level is None:
            labels.append(MODERATORS[moderator])
            continue
        labels.append(str(LEVELS.get(level, level)))
        for wave, dy, _ in WAVE_MARKS:
            n = prediction[(prediction["moderator"] == moderator) & (prediction["level"] == level)
                           & (prediction["questionnaire"] == "phq9") & (prediction["wave"] == wave)]["n"]
            if len(n):
                axes[-1].text(1.16, Y[(moderator, level)] + dy, f"{int(n.iloc[0])}",
                              transform=axes[-1].get_yaxis_transform(), ha="right", va="center",
                              fontsize=style.SIZE["note"] - 1)
    axes[-1].text(1.16, len(rows) - 1, "n", transform=axes[-1].get_yaxis_transform(), ha="right", va="center",
                  fontsize=style.SIZE["note"], fontweight="bold")
    axes[0].set_yticks([Y[row] for row in rows], labels, fontsize=style.SIZE["note"])
    for tick, (_, level) in zip(axes[0].get_yticklabels(), rows):
        if level is None:
            tick.set_fontweight("bold")
    label = fig.supxlabel("Partial r", fontsize=style.SIZE["label"], fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=style.LLM, marker="o", label="Week 6"),
                        Line2D([], [], color=style.LLM, marker="o", mfc="white", label="Week 18")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(w_pad=0.8)
    style.sublabel(fig, label, style.CONTROLS)
    figures.save(fig, pd.DataFrame(drawn), results, "supplement_subgroups")

    rows_t, bold = [], set()
    for moderator, name in {**MODERATORS, "care setting": "Care setting"}.items():
        bold.add(len(rows_t))
        rows_t.append([name, *[""] * len(QUESTIONNAIRES)])
        for result, wave, head in (("agreement", "baseline", "Agreement"), ("prediction", "week6", "Week 6"),
                                   ("prediction", "week18", "Week 18")):
            cell = table[(table["moderator"] == moderator) & (table["result"] == result) & (table["wave"] == wave)
                         & (table["level"] == supplement.INTERACTION)].set_index("questionnaire")["p"]
            rows_t.append([f"   {head}", *[style.p(cell.get(q, np.nan)) for q in QUESTIONNAIRES]])
    style.table(rows_t, ["", *[f"{SHORT[q]}\ninteraction p" for q in QUESTIONNAIRES]],
                results / "supplement_subgroups_interaction", widths=[0.28, 0.18, 0.18, 0.18, 0.18], bold=bold)

    agreement = groups[groups["result"] == "agreement"]
    rows_t, bold = [], set()
    for moderator, name in MODERATORS.items():
        bold.add(len(rows_t))
        rows_t.append([name, *[""] * len(QUESTIONNAIRES)])
        for level in kept(prediction, moderator):
            rr = agreement[(agreement["moderator"] == moderator) & (agreement["level"] == level)]
            rr = rr.set_index("questionnaire")
            rows_t.append([f"   {str(LEVELS.get(level, level))}",
                           *[f"{style.r(rr.loc[q, 'r'])} ({int(rr.loc[q, 'n'])})"
                             if q in rr.index and np.isfinite(rr.loc[q, "r"]) else DASH for q in QUESTIONNAIRES]])
    style.table(rows_t, ["", *[f"{SHORT[q]}\npartial r (n)" for q in QUESTIONNAIRES]],
                results / "supplement_subgroups_agreement", widths=[0.32, 0.17, 0.17, 0.17, 0.17], bold=bold)


# ---------- forests by care setting and visit type ----------

def forest(table: pd.DataFrame, moderator: str, names, order: list, results: Path, name: str) -> None:
    table = agreement_as_partial(table[table["moderator"] == moderator])
    prediction = table[(table["result"] == "prediction") & ~table["level"].isin(INTERACTIONS)]
    estimable = {lv for lv in prediction["level"] if prediction.loc[prediction["level"] == lv, "r"].notna().any()}
    size = table[(table["result"] == "agreement") & (table["questionnaire"] == "phq9")].set_index("level")["n"]
    first = [lv for o in order for lv in estimable if str(lv).lower() == o.lower()]
    levels = first + sorted((lv for lv in estimable if lv not in first), key=lambda lv: -size.get(lv, 0))
    if not levels:
        return
    if len(levels) > len(style.GROUPS):
        raise ValueError(f"{moderator}: {len(levels)} groups, more than the {len(style.GROUPS)} group colors")
    color = dict(zip(levels, style.GROUPS))
    columns = [("agreement", "baseline", "Agreement"), *[("prediction", w, head) for w, head in WAVES.items()]]
    fig, axes = plt.subplots(len(QUESTIONNAIRES), len(columns), figsize=style.size("full", 0.8 + 0.09 * len(levels)),
                             sharey=True, squeeze=False)
    top = len(levels) - 1
    shown = table[~table["level"].isin(INTERACTIONS)]
    low, high = x_range(pd.concat([shown["lo"], shown["hi"]]), -0.1, 0.9)
    low = max(low, -1)
    for i, (q, title) in enumerate(QUESTIONNAIRES.items()):
        for j, (result, wave, head) in enumerate(columns):
            ax = axes[i, j]
            cell = table[(table["result"] == result) & (table["questionnaire"] == q) & (table["wave"] == wave)]
            cell = cell.set_index("level")
            for k, level in enumerate(levels):
                if level in cell.index and np.isfinite(cell.loc[level, "r"]):
                    row = cell.loc[level]
                    ax.plot([row["lo"], row["hi"]], [top - k] * 2, color=color[level], lw=1.8)
                    ax.plot(row["r"], top - k, "o", color=color[level])
                    ax.text(1.2, top - k, f"{int(row['n'])}", transform=ax.get_yaxis_transform(), ha="right",
                            va="center", fontsize=style.SIZE["note"])
            if supplement.INTERACTION in cell.index and np.isfinite(cell.loc[supplement.INTERACTION, "p"]):
                ax.text(0.0, 1.0, "Interaction " + style.p_text(cell.loc[supplement.INTERACTION, "p"]),
                        transform=ax.transAxes, ha="left", va="bottom", fontsize=style.SIZE["note"])
            ax.text(1.2, top + 0.75, "n", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=style.SIZE["note"], fontweight="bold")
            style.zero_line(ax, axis="x")
            ax.set_xlim(low, high)
            style.r_ticks(ax, low, high, 0.4)
            ax.set_xlim(low, high)
            ax.set_ylim(-0.7, top + 0.9)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(head, pad=18)
            if j == 0:
                ax.set_ylabel(figures.wrap(title), rotation=0, ha="right", va="center", labelpad=6)
    fig.legend(handles=[Line2D([], [], color=color[lv], marker="o", label=names(lv)) for lv in levels],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(levels) if len(levels) <= 4 else 3)
    middle = axes[-1, len(columns) // 2]
    middle.set_xlabel("Partial r")
    fig.tight_layout(h_pad=1.2, w_pad=2.0)
    left, right = axes[-1, 0].get_position(), axes[-1, -1].get_position()
    middle.xaxis.label.set_x(((left.x0 + right.x1) / 2 - middle.get_position().x0) / middle.get_position().width)
    figures.save(fig, table, results, name)


def value(measure: str, v, sd) -> str:
    if pd.isna(v):
        return DASH
    if "share" in measure:
        return style.fixed(v * 100)
    if "median" in measure or measure == "participants":
        return style.fixed(v)
    return f"{style.fixed(v, 1)} ({style.fixed(sd, 1)})"


def measure_name(measure: str) -> str:
    if measure.startswith("setting ") and measure.endswith(", share"):
        return f"In {measure[len('setting '):-len(', share')]}, %"
    return MEASURES.get(measure, measure)


def casemix_table(table: pd.DataFrame, columns: list[tuple], results: Path, name: str, width: str = "full") -> None:
    """columns: (selector of the table's rows, header)."""
    rows = []
    for measure in table["measure"].unique():
        row = [measure_name(measure)]
        for chosen, _ in columns:
            v = table[chosen & (table["measure"] == measure)]
            row.append(value(measure, v["value"].iloc[0], v["sd"].iloc[0]) if len(v) else DASH)
        rows.append(row)
    style.table(rows, ["", *[head for _, head in columns]], results / name,
                widths=[0.28 if width == "landscape" else 0.36,
                        *[(0.72 if width == "landscape" else 0.64) / len(columns)] * len(columns)], width=width)


def setting_casemix(table: pd.DataFrame, results: Path) -> None:
    present = [s for s in table["setting"].unique() if s != "all settings"]
    order = [s for o in figures.SETTINGS for s in present if s.lower() == o.lower()]
    order += [s for s in present if s not in order]
    columns = [(table["setting"] == "all settings", "All")]
    head = lambda s: s.replace(" (", "\n(") if " (" in s else s.replace(" ", "\n", 1)   # two header lines
    columns += [(table["setting"] == s, head(setting_name(s))) for s in order]
    casemix_table(table, columns, results, "supplement_setting_casemix")


def visit_casemix(table: pd.DataFrame, results: Path) -> None:
    columns = [((table["moderator"] == "visit format") & (table["group"] == "all"), "All with\na format")]
    for group in ("Video", "In person"):
        if group in set(table.loc[table["moderator"] == "visit format", "group"]):
            columns.append(((table["moderator"] == "visit format") & (table["group"] == group),
                            group.replace(" ", "\n")))
    services = [g for g in table.loc[table["moderator"] == "service", "group"].unique() if g != "all"]
    for group in [g for g in SERVICE_ORDER if g in services] + [g for g in services if g not in SERVICE_ORDER]:
        columns.append(((table["moderator"] == "service") & (table["group"] == group),
                        "\n".join(textwrap.wrap(str(LEVELS.get(group, group)), 12))))
    casemix_table(table[table["moderator"].isin(["visit format", "service"])], columns, results,
                  "supplement_visit_casemix", width="landscape")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", type=Path)
    ap.add_argument("results", type=Path)
    a = ap.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    style.apply()
    found = {name: figures.read(a.outputs, f"{name}.csv") for name in
             ("concurrent", "pansi_floor", "global_rating", "global_rating_bins", "subgroups", "setting_casemix",
              "visit_type", "visit_casemix", "rater_models", "model_agreement")}
    if found["pansi_floor"] is not None:
        floor(found["pansi_floor"], a.results)
    if found["global_rating"] is not None and found["global_rating_bins"] is not None:
        global_rating(found["global_rating"], found["global_rating_bins"], found["concurrent"], a.results)
    if found["subgroups"] is not None:
        subgroups(found["subgroups"], a.results)
        forest(found["subgroups"], "care setting", setting_name, list(figures.SETTINGS), a.results,
               "supplement_setting")
    if found["setting_casemix"] is not None:
        setting_casemix(found["setting_casemix"], a.results)
    if found["visit_type"] is not None:
        forest(found["visit_type"], "visit format", str, ["Video", "In person"], a.results, "supplement_visit_format")
        forest(found["visit_type"], "service", lambda lv: LEVELS.get(lv, lv), SERVICE_ORDER, a.results,
               "supplement_visit_service")
    if found["visit_casemix"] is not None:
        visit_casemix(found["visit_casemix"], a.results)
    if found["rater_models"] is not None and found["rater_models"]["r"].notna().any():
        models(found["rater_models"], a.results)
    if found["model_agreement"] is not None and found["model_agreement"]["r"].notna().any():
        model_agreement(found["model_agreement"], a.results)
    print("\n".join(sorted(path.name for path in a.results.iterdir() if path.name.startswith("supplement"))))


if __name__ == "__main__":
    main()
