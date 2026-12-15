# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 10: figures, the values each plots, and the summary tables.

    python 10_figures.py <step outputs folder> <results folder> [--points <input folder>]

Reads steps 05-09's outputs, skipping figures without inputs; --points writes figure1_points and
supplement_global_points (Figure 1 and the supplement's global rating, a dot per person) to outputs only. Each
figure as PNG (300 dpi) and PDF at the printed size, with the values it plots in <name>_data.csv.

Writes to the results folder:
    figure1         LLM rating by bin of the baseline self-report (step 06)
    figure2         agreement with the baseline self-report by note version (step 06)
    figure3         Figure 3: figure3a over figure3b
    figure3a        prediction beyond baseline (step 07)
    figure3b        prediction by time to the later survey (step 07)
    figure4         prediction of later suicidal ideation (step 08); * bootstrap p of the gain < .05
    efigure1        results by note type (step 09)
    table1, table2  participant characteristics (step 05), agreement at the primary version (step 06); also CSV
    tables.md       the same two tables as text
"""
import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import config  # noqa: E402
import schema  # noqa: E402
import stats  # noqa: E402
import style  # noqa: E402
from inputs import read_inputs  # noqa: E402

QUESTIONNAIRES = {"phq9": "Depression (PHQ-9)", "gad7": "Anxiety (GAD-7)", "pcl5": "PTSD (PCL-5)",
                  "pansi_neg": "Suicidal ideation (PANSI−)"}
VERSIONS = {"raw": "Raw", "regex": "Regex", "rules": "Regex\n+ rules", "llm_rules": "LLM\n+ rules",
            "llm_rules_deid": "De-\nidentified", "no_assessment_deid": "No\nassessment"}
WAVES = {"week6": "Week 6", "week18": "Week 18"}
SAMPLES = {"analysis": "All participants", "baseline before the note": "Baseline survey before the intake visit"}
SHOWN = {"note": 60, "baseline survey": 100}   # Figure 3B draws a band with at least this many people
SUB = (0.19, -0.19)                            # two estimates per forest row: upper and lower
SEPARATOR = "#bfbfbf"


def wrap(title: str) -> str:
    """Narrow row labels: 'Depression\n(PHQ-9)', 'Suicidal\nideation\n(PANSI-)'."""
    return title.replace(" (", "\n(").replace("Suicidal ideation", "Suicidal\nideation")


def forest_rows(ax, n_rows: int) -> None:
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for k in range(n_rows - 1):
        ax.axhline(k + 0.5, color=SEPARATOR, lw=0.6, zorder=0)


def read(folder: Path, name: str) -> pd.DataFrame | None:
    path = folder / name
    return pd.read_csv(path) if path.exists() else None


def save(fig, data: pd.DataFrame, results: Path, name: str) -> None:
    style.save(fig, results / name)
    data.to_csv(results / f"{name}_data.csv", index=False)


def figure3a(prediction: pd.DataFrame, results: Path) -> None:
    data = prediction[prediction["covariates"] == "+ demographics"].copy()
    qs = list(QUESTIONNAIRES)
    fig, axes = plt.subplots(1, len(WAVES), figsize=style.size("full", 0.5), sharey=True)
    for ax, (wave, head) in zip(axes, WAVES.items()):
        forest_rows(ax, len(qs))
        for k, q in enumerate(qs):
            y0 = len(qs) - 1 - k
            for off, (sample, color) in zip(SUB, zip(SAMPLES, style.GROUPS)):
                row = data[(data["sample"] == sample) & (data["questionnaire"] == q) & (data["wave"] == wave)]
                if not len(row) or pd.isna(row["r"].iloc[0]):
                    continue
                row = row.iloc[0]
                ax.plot([row["lo"], row["hi"]], [y0 + off] * 2, color=color, lw=1.8)
                ax.plot(row["r"], y0 + off, "o", color=color, zorder=4)
                ax.text(1.17, y0 + off, f"{int(row['n']):,}", transform=ax.get_yaxis_transform(), ha="right",
                        va="center", fontsize=style.SIZE["note"])
        ax.text(1.17, len(qs) - 0.45, "n", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=style.SIZE["note"], fontweight="bold")
        style.zero_line(ax, axis="x")
        low = min(-0.15, np.floor(data["lo"].min() * 20) / 20 - 0.05) if data["lo"].notna().any() else -0.15
        high = max(0.45, np.ceil(data["hi"].max() * 20) / 20 + 0.05) if data["hi"].notna().any() else 0.45
        ax.set_xlim(low, high)
        style.r_ticks(ax, low + 0.05, high, 0.1 if high - low <= 0.7 else 0.2)
        ax.set_title(head)
    axes[0].set_yticks(range(len(qs)), [wrap(QUESTIONNAIRES[q]) for q in reversed(qs)])
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], color=c, marker="o", label=label)
                        for label, c in zip(SAMPLES.values(), style.GROUPS)],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    label = fig.supxlabel("Partial r", fontsize=style.SIZE["label"], fontweight="bold")
    fig.tight_layout(w_pad=4)
    style.sublabel(fig, label, style.CONTROLS)
    save(fig, data, results, "figure3a")


def figure3b(horizon: pd.DataFrame, results: Path) -> None:
    bands = list(config.HORIZON_BANDS)
    edges = [low for low, _ in config.HORIZON_BANDS.values()][1:]
    data = horizon[horizon["n"] >= horizon["line"].map(SHOWN)].copy()
    open_band = data[(data["band"] == bands[-1]) & (data["line"] == "note")]["median_weeks"]
    ticks = [(low + high) / 2 / 7 if high is not None else (open_band.mean() if len(open_band) else (low + 28) / 7)
             for low, high in config.HORIZON_BANDS.values()]              # an open band at its plotted median
    labels = [band.replace(" weeks", "") for band in bands]
    top = max(0.75, data["hi"].max() + 0.1) if data["hi"].notna().any() else 0.75
    bottom = min(-0.15, np.floor((data["lo"].min() - 0.05) * 20) / 20) if data["lo"].notna().any() else -0.15
    fig, axes = plt.subplots(2, 2, figsize=style.size("full", 0.78), sharex=True, sharey=True)
    for ax, (q, title) in zip(axes.ravel(), QUESTIONNAIRES.items()):
        note = data[(data["questionnaire"] == q) & (data["line"] == "note")].set_index("band").reindex(bands)
        ax.fill_between(note["median_weeks"], note["lo"], note["hi"], color=style.LLM, alpha=style.BAND_ALPHA, lw=0,
                        zorder=2)                                          # a hidden band breaks the line
        ax.plot(note["median_weeks"], note["r"], "-o", color=style.LLM, zorder=4)
        shown = note["r"].notna().to_numpy()
        alone = shown & ~np.r_[False, shown[:-1]] & ~np.r_[shown[1:], False]
        ax.errorbar(note["median_weeks"][alone], note["r"][alone], yerr=[(note["r"] - note["lo"])[alone],
                    (note["hi"] - note["r"])[alone]], fmt="none", color=style.LLM, zorder=3)
        base = data[(data["questionnaire"] == q) & (data["line"] == "baseline survey")]
        ax.errorbar(base["median_weeks"], base["r"], yerr=[base["r"] - base["lo"], base["hi"] - base["r"]], fmt="o",
                    color=style.SURVEY, zorder=3)
        for x, hi, n in zip(base["median_weeks"], base["hi"], base["n"]):
            ax.text(x, hi + 0.025, f"n={int(n)}", ha="center", va="bottom", fontsize=style.SIZE["note"])
        counts = horizon[(horizon["questionnaire"] == q) & (horizon["line"] == "note")].set_index("band")["n"]
        for x, band in zip(ticks, bands):
            if counts.get(band, 0) >= SHOWN["note"]:
                ax.text(x, -0.13, f"n={int(counts[band])}", transform=ax.get_xaxis_transform(), ha="center",
                        va="top", fontsize=style.SIZE["note"])
        style.zero_line(ax)
        for edge in edges:
            ax.axvline(edge / 7, color=style.GRID, lw=0.8, zorder=0)
        ax.set_xlim(0, max(ticks[-1], data["median_weeks"].max() if len(data) else 0) + 2)
        ax.set_xticks(ticks, labels)
        ax.tick_params(axis="x", length=0, labelbottom=True)
        style.r_ticks(ax, bottom, top, 0.2, axis="y")
        ax.set_ylim(bottom, top)
        ax.set_title(title)
    fig.supylabel("Partial r", fontsize=style.SIZE["label"], fontweight="bold")
    fig.supxlabel("Weeks to later survey", fontsize=style.SIZE["label"], fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=style.LLM, marker="o",
                               label="Intake note, controlling for baseline survey + covariates"
                                     "\n+ time gaps (baseline to note, note to follow-up)"),
                        Line2D([], [], color=style.SURVEY, marker="o", lw=0,
                               label="Baseline survey, controlling for intake note + covariates"
                                     "\n+ time gaps (baseline to note, baseline to follow-up)")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    fig.tight_layout(h_pad=2.2, w_pad=1.5)
    save(fig, data, results, "figure3b")


def agreement_text(row) -> str:
    return f"r = {style.r(row['r'])}\npartial r = {style.r(row['r_adjusted'])}"


def scatter_panel(ax, q: str, title: str, low: float, top: float, concurrent: pd.DataFrame | None,
                  score: str = "item sum") -> None:
    """Shared axes, the agreement text and n for one Figure 1 panel."""
    if concurrent is not None:
        row = concurrent[(concurrent["version"] == config.PRIMARY_VERSION) & (concurrent["score"] == score)
                         & (concurrent["questionnaire"] == q)]
        if len(row):
            row = row.iloc[0]
            ax.text(0.04, 0.96, agreement_text(row), transform=ax.transAxes, va="top", fontsize=style.SIZE["tick"],
                    linespacing=1.4)
            ax.text(0.96, 0.04, f"n={int(row['n']):,}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=style.SIZE["note"])
    ax.set_xlim(low, top)
    ax.set_ylim(low, top)
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(5, integer=True))
    ax.set_title(title)


def figure1(bins: pd.DataFrame, concurrent: pd.DataFrame | None, results: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=style.size("full", 0.92))
    for ax, (q, title) in zip(axes.ravel(), QUESTIONNAIRES.items()):
        rows = bins[bins["questionnaire"] == q]
        low = schema.MEASURES[config.OWN_BASELINE[q]][0]
        top = 1.05 * max(rows["self_report"].max(), rows["llm_hi"].max()) if len(rows) else 1
        if len(rows):
            fit = rows.iloc[0]
            x0, x1 = rows["self_report"].min(), rows["self_report"].max()
            ax.plot([x0, x1], [fit["fit_intercept"] + fit["fit_slope"] * x0, fit["fit_intercept"] + fit["fit_slope"] * x1],
                    color=style.LLM, lw=1.4, zorder=2)
            ax.errorbar(rows["self_report"], rows["llm"], yerr=[rows["llm"] - rows["llm_lo"], rows["llm_hi"] - rows["llm"]],
                        fmt="o", color=style.LLM, zorder=3)
        scatter_panel(ax, q, title, low, top, concurrent)
    fig.supxlabel("Self-report", fontsize=style.SIZE["label"], fontweight="bold")
    fig.supylabel("LLM rating", fontsize=style.SIZE["label"], fontweight="bold")
    fig.tight_layout(h_pad=1.5, w_pad=2)
    data = bins
    if concurrent is not None:
        printed = concurrent[(concurrent["version"] == config.PRIMARY_VERSION) & (concurrent["score"] == "item sum")]
        printed = printed[["questionnaire", "n", "r", "r_adjusted"]].rename(
            columns={"n": "agreement_n", "r": "agreement_r", "r_adjusted": "agreement_partial_r"})
        data = bins.merge(printed, on="questionnaire", how="left")
    save(fig, data, results, "figure1")


POINTS = {"figure1_points": ("item_sum", "Self-report", "LLM rating"),
          "supplement_global_points": ("global", "Baseline survey", "LLM global rating")}


def figure1_points(inputs: Path, outputs: Path, concurrent: pd.DataFrame | None) -> None:
    """Figure 1 and the supplement's global rating with one dot per person (jittered sideways) and the least-squares
    line fitted to the dots, from the lowest to the highest self-report. Participant-level: outputs folder only."""
    step06 = importlib.import_module("06_concurrent_validity")
    tables = read_inputs(inputs, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(outputs / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    for name, (score, xlabel, ylabel) in POINTS.items():
        points(step06.pairs(sample, tables, score), concurrent, step06.SCORES[score], xlabel, ylabel, outputs / name)


def points(people: dict, concurrent: pd.DataFrame | None, score: str, xlabel: str, ylabel: str, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=style.size("full", 0.92))
    for ax, (q, title) in zip(axes.ravel(), QUESTIONNAIRES.items()):
        both = people.get(q, pd.DataFrame(columns=["own", "llm"]))
        low = schema.MEASURES[config.OWN_BASELINE[q]][0]
        top = 1.05 * max(both["own"].max(), both["llm"].max()) if len(both) else 1
        if len(both) > 2:
            jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(both))    # whole-number scores stack otherwise
            ax.scatter(both["own"] + jitter, both["llm"], s=6, color=style.LLM, alpha=0.3, linewidths=0, zorder=2)
            if both["own"].nunique() > 1:
                fit = stats.line(both["own"], both["llm"])
                x0, x1 = both["own"].min(), both["own"].max()
                ax.plot([x0, x1], [fit["intercept"] + fit["slope"] * x0, fit["intercept"] + fit["slope"] * x1],
                        color=style.INK, lw=1.4, zorder=3)
        scatter_panel(ax, q, title, low, top, concurrent, score)
    fig.supxlabel(xlabel, fontsize=style.SIZE["label"], fontweight="bold")
    fig.supylabel(ylabel, fontsize=style.SIZE["label"], fontweight="bold")
    fig.tight_layout(h_pad=1.5, w_pad=2)
    style.save(fig, path)


def figure2(concurrent: pd.DataFrame, results: Path) -> None:
    data = concurrent[concurrent["score"] == "item sum"].copy()
    fig, ax = plt.subplots(figsize=style.size("full", 0.55))
    x = np.arange(len(VERSIONS))
    primary = list(VERSIONS).index(config.PRIMARY_VERSION)
    ax.axvspan(primary - 0.35, primary + 0.35, color="#f0f0f0", zorder=0, lw=0)
    ax.text(primary, 1.0, "Primary", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=style.SIZE["note"])
    ends = []
    for k, (q, title) in enumerate(QUESTIONNAIRES.items()):
        rows = data[data["questionnaire"] == q].set_index("version").reindex(list(VERSIONS))
        ax.errorbar(x + (k - 1.5) * 0.06, rows["r_adjusted"], yerr=[rows["r_adjusted"] - rows["lo_adjusted"],
                                                                     rows["hi_adjusted"] - rows["r_adjusted"]],
                    color=style.GROUPS[k], marker="o", markersize=4.5, lw=1.6, elinewidth=1, zorder=3)
        last = rows["r_adjusted"].dropna()
        if len(last):
            ends.append((title.split(" (")[1].rstrip(")"), last.iloc[-1], style.GROUPS[k]))
    top = max(0.8, np.ceil((data["hi_adjusted"].max() + 0.02) * 10) / 10) if data["hi_adjusted"].notna().any() else 0.8
    bottom = min(0, np.floor((data["lo_adjusted"].min() - 0.02) * 10) / 10) if data["lo_adjusted"].notna().any() else 0
    placed = np.array([y for _, y, _ in ends])
    for a, b in zip(np.argsort(placed), np.argsort(placed)[1:]):
        placed[b] = max(placed[b], placed[a] + 0.05 * (top - bottom) / 0.8)
    for (name, _, color), y in zip(ends, placed):
        ax.plot([len(VERSIONS) - 1 + 0.18, len(VERSIONS) - 1 + 0.32], [y, y], color=color, lw=1.8, clip_on=False)
        ax.text(len(VERSIONS) - 1 + 0.36, y, name, va="center", fontsize=style.SIZE["tick"])
    ax.set_xticks(x, VERSIONS.values())
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.4, len(VERSIONS) - 0.4)                              # end labels sit outside, unclipped
    ax.set_ylim(bottom, top)
    style.r_ticks(ax, bottom, top, 0.2, axis="y")
    label = ax.set_ylabel("Partial r", labelpad=20)
    ax.set_xlabel("Note version")
    fig.tight_layout()
    fig.canvas.draw()
    box = label.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(box.x1 + 0.003, (box.y0 + box.y1) / 2, style.DEMOGRAPHICS, rotation=90, ha="left", va="center",
             fontsize=style.SIZE["legend"])
    save(fig, data[["version", "questionnaire", "n_adjusted", "r_adjusted", "lo_adjusted", "hi_adjusted"]], results,
         "figure2")


def figure4(ideation: pd.DataFrame, results: Path) -> None:
    groups = {"all": "All participants", "no ideation at baseline": "No ideation at baseline"}
    controls = {"all": "controlling for baseline\nPANSI\u2212 and demographics",
                "no ideation at baseline": "controlling for demographics"}
    data = ideation.set_index(["group", "wave"])
    keys = [(g, w) for g in groups for w in WAVES if (g, w) in data.index]
    fig, ax = plt.subplots(figsize=style.size("full", 0.6))
    ys = np.arange(len(keys))[::-1]
    ax.axvline(0.5, color=style.REF, lw=0.9, zorder=1)
    labels = []
    for y, key in zip(ys, keys):
        row = data.loc[key]
        if pd.notna(row["auc_without"]) and pd.notna(row["auc_with"]):
            ax.annotate("", xy=(row["auc_with"], y), xytext=(row["auc_without"], y), zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color="#8c8c8c", lw=1.6, mutation_scale=12, shrinkA=4,
                                        shrinkB=3.5))
        ax.plot(row["auc_without"], y, "o", color=style.SURVEY, ms=7, zorder=3)
        ax.plot(row["auc_with"], y, "o", color=style.LLM, ms=7, zorder=4)
        star = "*" if pd.notna(row["p"]) and row["p"] < 0.05 else ""
        gain = f"+{style.r(row['gain'])}" if pd.notna(row["gain"]) and row["gain"] >= 0 else style.r(row["gain"])
        ax.text(1.0, y, f"{gain}{star}\n({style.ci(row['lo'], row['hi'])})", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=style.SIZE["note"], linespacing=1.2)
        labels.append(f"{groups[key[0]]}, {WAVES[key[1]].lower()}\n{controls[key[0]]}\n"
                      f"{int(row['events'])} of {int(row['n'])} with ideation")
    ax.text(1.0, len(keys) - 0.45, "Gain (95% CI)", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=style.SIZE["note"], fontweight="bold")
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    values = ideation[["auc_without", "auc_with"]].stack()
    low = min(0.45, np.floor(values.min() * 20) / 20 - 0.05) if len(values) else 0.45
    high = max(0.9, np.ceil(values.max() * 20) / 20) if len(values) else 0.9
    ax.set_xlim(low, high)
    ax.set_xticks(np.round(np.arange(np.ceil(low * 10) / 10, high + 1e-9, 0.1), 1))
    ax.xaxis.set_major_formatter(lambda v, _: style.r(v, 1))
    ax.set_xlabel("AUC")
    for k in range(len(keys) - 1):
        ax.axhline(k + 0.5, color=SEPARATOR, lw=0.6, zorder=0)
    ax.legend(handles=[Line2D([], [], color=style.SURVEY, marker="o", lw=0, label="Without LLM rating"),
                       Line2D([], [], color=style.LLM, marker="o", lw=0, label="With LLM rating")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    save(fig, ideation, results, "figure4")


EDUCATION = ["Less than a high school diploma", "High school graduate or GED", "Some college credit, no degree",
             "Trade/technical/vocational training", "Associate degree", "Bachelor's degree", "Master's degree",
             "Doctorate degree"]   # answer options, in order
EDUCATION_SHORT = {"Less than a high school diploma": "Less than high school",
                   "Some college credit, no degree": "Some college, no degree",
                   "Trade/technical/vocational training": "Trade or vocational training"}
SETTINGS = {"RUB Clinics": "Outpatient psychiatry", "UHS": "UHS (student health)",
            "BHCC": "BHCC (primary care)"}   # care settings, in this order
BASELINES = {"PHQ-9": "phq9", "GAD-7": "gad7", "PCL-5": "pcl5", "PANSI negative": "pansi_neg"}
RACE_NAMES = {"Multiple Races": "Multiple races", "American Indian/Alaska Native": "American Indian or Alaska Native"}
RACE_LAST = ["Something else", "Other", "Prefer not to answer", "Missing"]   # after the named groups, in this order


TABLE1_SAMPLES = {"analysis": "Analysis sample", "week 6 prediction sample": "Week 6\nprediction sample",
                  "week 18 prediction sample": "Week 18\nprediction sample"}   # Table 1's columns; step 05 also
                                                                              # writes "all index notes"


def table1(table: pd.DataFrame, results: Path) -> None:
    table = table.fillna({"category": ""})
    samples = [s for s in TABLE1_SAMPLES if s in set(table["sample"])]
    get = {s: table[table["sample"] == s].set_index(["characteristic", "category"]) for s in samples}
    rows, bold = [], set()

    def count(characteristic, category, label, indent="   ", only=None):
        """n (%) per sample; with `only`, other samples show a dash."""
        cells = []
        for s in samples:
            if only is not None and s not in only:
                cells.append("\u2013")
                continue
            row = get[s].loc[(characteristic, category)] if (characteristic, category) in get[s].index else None
            if row is None or row["n"] == 0:
                cells.append("0 (0)")
            elif pd.isna(row["pct"]):
                cells.append(f"{int(row['n']):,} (\u2013)")
            else:
                cells.append(f"{int(row['n']):,} ({'<1' if row['pct'] < 0.5 else style.fixed(row['pct'])})")
        rows.append([f"{indent}{label}", *cells])

    def mean(characteristic, label):
        cells = []
        for s in samples:
            row = get[s].loc[(characteristic, "")] if (characteristic, "") in get[s].index else None
            if row is None or pd.isna(row["mean"]):
                cells.append("\u2013")
                continue
            digits = 0 if row["mean"] > 100 else 1
            text = f"{style.fixed(row['mean'], digits)} ({style.fixed(row['sd'], digits)})"
            cells.append(text)
        rows.append([label, *cells])

    def answered(characteristic, label):
        """How many in each sample have a value (for a measure not everyone completed)."""
        cells = []
        for s in samples:
            row = get[s].loc[(characteristic, "")] if (characteristic, "") in get[s].index else None
            cells.append("\u2013" if row is None else f"{int(row['n']):,}")
        rows.append([label, *cells])

    def categories(characteristic, order=None):
        """Every category in either sample: those in `order` first (case ignored), then the rest as found."""
        present = list(dict.fromkeys(c for s in samples if characteristic in get[s].index.get_level_values(0)
                                     for c in get[s].loc[characteristic].index))
        first = [c for o in (order or []) for c in present if c.lower() == o.lower()]
        return first + [c for c in present if c not in first]

    def group(characteristic, label, order=None, names=None, last=None):
        """A bold heading and one row per category. With `last`, categories go in alphabetical order of their
        shown names (JAMA style for race and ethnicity), and those in `last` (case ignored) follow in that order."""
        bold.add(len(rows))
        rows.append([label, *[""] * len(samples)])
        lower = {k.lower(): v for k, v in (names or {}).items()}
        shown = {c: lower.get(c.lower(), c) for c in categories(characteristic, order)}
        found = list(shown)
        if last is not None:
            rank = {c.lower(): i for i, c in enumerate(last)}
            found.sort(key=lambda c: (rank.get(c.lower(), -1), shown[c].casefold()))
        for category in found:
            count(characteristic, category, shown[category])

    def yes_no(characteristic, label, indent="   ", only=None):
        rows.append([f"{indent}{label}", *[""] * len(samples)])
        for category in categories(characteristic, ["Yes", "No", "Missing"]):
            count(characteristic, category, category, indent + "   ", only)

    mean("Age, y", "Age, y, mean (SD)")
    group("Gender", "Gender, n (%)")
    group("Race", "Race, n (%)", names=RACE_NAMES, last=RACE_LAST)
    group("Hispanic ethnicity", "Hispanic ethnicity, n (%)", ["yes"], {"yes": "Hispanic", "no": "Not Hispanic"})
    group("Education", "Education, n (%)", EDUCATION, EDUCATION_SHORT)
    group("Department type", "Care setting, n (%)", list(SETTINGS), SETTINGS)
    bold.add(len(rows))
    rows.append(["Intake note", *[""] * len(samples)])
    yes_no("Note written with ambient AI scribe", "Ambient AI scribe, n (%)")
    mean("Note length, words", "   Length, words, mean (SD)")
    bold.add(len(rows))
    rows.append(["Baseline survey, mean (SD)", *[""] * len(samples)])
    for name, q in BASELINES.items():
        mean(f"Baseline {name}", f"   {QUESTIONNAIRES[q]}")
        if q == "pcl5":                                                 # not everyone completed the PCL-5
            answered(f"Baseline {name}", "      With a PCL-5 score, n")
    yes_no("Any suicidal ideation at baseline", "Any suicidal ideation, n (%)")
    bold.add(len(rows))
    rows.append(["Later survey completed, n (%)", *[""] * len(samples)])
    for wave in ("week 6", "week 18"):
        yes_no(f"Completed {wave} survey after the note", wave[0].upper() + wave[1:], only=["analysis"])
        # the prediction samples are defined by these surveys, so only the analysis sample is shown
    header = [""]
    for s in samples:
        n = get[s].loc[("Participants", ""), "n"] if ("Participants", "") in get[s].index else np.nan
        header.append(f"{TABLE1_SAMPLES[s]}\n(n={int(n):,})" if pd.notna(n) else TABLE1_SAMPLES[s])
    style.table(rows, header, results / "table1", widths=[0.40, *[0.60 / len(samples)] * len(samples)], bold=bold)


def count_text(n) -> str:
    return "\u2013" if pd.isna(n) else f"{int(n):,}"


def table2(concurrent: pd.DataFrame, results: Path) -> None:
    data = concurrent[(concurrent["version"] == config.PRIMARY_VERSION) & (concurrent["score"] == "item sum")]
    data = data.set_index("questionnaire")
    rows = []
    for q, title in QUESTIONNAIRES.items():
        if q not in data.index:
            continue
        row = data.loc[q]
        rows.append([title, count_text(row["n"]), f"{style.r(row['r'])} ({style.ci(row['lo'], row['hi'])})",
                     count_text(row["n_adjusted"]),
                     f"{style.r(row['r_adjusted'])} ({style.ci(row['lo_adjusted'], row['hi_adjusted'])})"])
    style.table(rows, ["", "n", "r (95% CI)", "n", "Partial r (95% CI)"], results / "table2",
                widths=[0.34, 0.10, 0.23, 0.10, 0.23])


def efigure1(difference: pd.DataFrame, results: Path) -> None:
    qs = list(QUESTIONNAIRES)
    types = {"ambient AI": "Ambient AI note", "traditional": "Conventional note"}
    panels = {"agreement": "Agreement", **WAVES}
    fig, axes = plt.subplots(1, len(panels), figsize=style.size("full", 0.6), sharey=True)
    shown = difference[difference["note_type"].isin(types)]
    low = min(-0.1, np.floor(shown["lo"].min() * 10) / 10) if shown["lo"].notna().any() else -0.1
    high = max(0.9, np.ceil(shown["hi"].max() * 10) / 10) if shown["hi"].notna().any() else 0.9
    for ax, (result, head) in zip(axes, panels.items()):
        forest_rows(ax, len(qs))
        style.zero_line(ax, axis="x")
        cell = difference[difference["result"] == result]
        for k, q in enumerate(qs):
            y0 = len(qs) - 1 - k
            rows = cell[cell["questionnaire"] == q].set_index("note_type")
            for off, (note_type, color) in zip(SUB, zip(types, style.GROUPS)):
                if note_type not in rows.index or pd.isna(rows.loc[note_type, "r"]):
                    continue
                row = rows.loc[note_type]
                ax.plot([row["lo"], row["hi"]], [y0 + off] * 2, color=color, lw=1.8)
                ax.plot(row["r"], y0 + off, "o", color=color, zorder=4)
            if "difference" in rows.index:
                ax.text(1.04, y0, style.p(rows.loc["difference", "p"]), transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=style.SIZE["note"])
        ax.text(1.04, len(qs) - 0.45, "p", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                fontsize=style.SIZE["note"], fontweight="bold")
        ax.set_xlim(low, high)
        style.r_ticks(ax, low, high, 0.1 if high - low <= 0.8 else 0.2 if high - low <= 1.2 else 0.4)
        ax.set_xlim(low, high)
        ax.tick_params(axis="y", length=0)
        ax.set_title(head)
    axes[0].set_yticks(range(len(qs)), [wrap(QUESTIONNAIRES[q]) for q in reversed(qs)])
    fig.legend(handles=[Line2D([], [], color=c, marker="o", label=label)
                        for label, c in zip(types.values(), style.GROUPS)],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    label = fig.supxlabel("Partial r", fontsize=style.SIZE["label"], fontweight="bold")
    fig.tight_layout(w_pad=2.5)
    style.sublabel(fig, label, "p: difference between note types (Fisher z)")
    save(fig, difference, results, "efigure1")


def r_text(row) -> str:
    return f"{row['r']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]"


def tables(table1: pd.DataFrame | None, concurrent: pd.DataFrame | None) -> str:
    lines = []
    if table1 is not None:
        rows = table1[table1["sample"] == "analysis"].fillna({"category": ""}).set_index(["characteristic", "category"])
        lines += ["| Characteristic | Value |", "|---|---|"]
        lines.append(f"| Participants | {rows.loc[('Participants', ''), 'n'] if ('Participants', '') in rows.index else ''} |")
        for name in ["Age, y", *[f"Baseline {n}" for n in BASELINES], "Note length, words"]:
            if (name, "") in rows.index:
                row = rows.loc[(name, "")]
                lines.append(f"| {name}, mean (SD) | {style.fixed(row['mean'], 1)} ({style.fixed(row['sd'], 1)}) |")
        lines.append("")
    if concurrent is not None:
        rows = concurrent[(concurrent["version"] == config.PRIMARY_VERSION) & (concurrent["score"] == "item sum")]
        lines += ["| Questionnaire | n | r [95% CI] | n | r adjusted for demographics [95% CI] |",
                  "|---|---|---|---|---|"]
        for q, name in QUESTIONNAIRES.items():
            row = rows[rows["questionnaire"] == q]
            if len(row):
                row = row.iloc[0]
                adjusted = {k: row[f"{k}_adjusted"] for k in ("r", "lo", "hi")}
                lines.append(f"| {name} | {row['n']:.0f} | {r_text(row)} | {row['n_adjusted']:.0f} | "
                             f"{r_text(adjusted)} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--points", type=Path, metavar="INPUTS",
                    help="also draw the dot versions into the outputs folder, from this input folder")
    a = ap.parse_args()
    if a.points and a.outputs.resolve() == a.results.resolve():
        ap.error("--points writes a participant-level figure: the results folder must differ from the outputs folder")
    a.results.mkdir(parents=True, exist_ok=True)
    style.apply()
    found = {name: read(a.outputs, f"{name}.csv") for name in
             ("table1", "concurrent", "concurrent_bins", "prediction", "horizon", "ideation", "ambient_difference")}
    if found["table1"] is not None:
        table1(found["table1"], a.results)
    if found["prediction"] is not None:
        figure3a(found["prediction"], a.results)
    if found["horizon"] is not None:
        figure3b(found["horizon"], a.results)
    if found["prediction"] is not None and found["horizon"] is not None:
        style.stack(a.results, ["figure3a", "figure3b"], "figure3")
    if found["concurrent_bins"] is not None:
        figure1(found["concurrent_bins"], found["concurrent"], a.results)
    if found["concurrent"] is not None:
        table2(found["concurrent"], a.results)
        figure2(found["concurrent"], a.results)
    if found["ideation"] is not None:
        figure4(found["ideation"], a.results)
    if found["ambient_difference"] is not None:
        efigure1(found["ambient_difference"], a.results)
    if a.points:
        figure1_points(a.points, a.outputs, found["concurrent"])
    (a.results / "tables.md").write_text(tables(found["table1"], found["concurrent"]))
    print("\n".join(sorted(path.name for path in a.results.iterdir())))


if __name__ == "__main__":
    main()
