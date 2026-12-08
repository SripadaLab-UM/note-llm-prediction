# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 10: figures, the values each plots, and the summary tables.

    python 10_figures.py <step outputs folder> <results folder> [--points <input folder>]

Reads steps 05-09's outputs, skipping figures without inputs; --points writes figure2_points.png to outputs only.

Writes to the results folder:
    figure1.png, figure1_data.csv   prediction beyond baseline (step 07)
    figure1b.png, figure1b_data.csv prediction by time to the later survey (step 07)
    figure2.png, figure2_data.csv   LLM score by bin of the baseline self-report (step 06)
    figure3.png, figure3_data.csv   agreement with the baseline self-report by note version (step 06)
    figure4.png, figure4_data.csv   prediction of later suicidal ideation (step 08); * likelihood-ratio p < .05
    efigure1.png, efigure1_data.csv results by note type (step 09)
    tables.md                       participant summary (step 05) and agreement at the primary version (step 06)
"""
import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
import stats  # noqa: E402
from inputs import read_inputs  # noqa: E402

QUESTIONNAIRES = {"phq9": "PHQ-9", "gad7": "GAD-7", "pcl5": "PCL-5", "pansi_neg": "PANSI negative"}
VERSIONS = {"raw": "Raw note", "regex": "Basic regex", "rules": "Regex + rules", "llm_rules": "LLM + rules",
            "llm_rules_deid": "LLM + rules,\nde-identified", "no_assessment_deid": "No assessment,\nde-identified"}
WAVES = {"week6": "Week 6", "week18": "Week 18"}
SAMPLES = {"analysis": "All", "baseline before the note": "Baseline survey before the note"}
TEAL, BLUE, PURPLE, ORANGE = "#1d625f", "#2a6db0", "#6a4c93", "#c46a17"   # the draft's colors
LINES = {"phq9": TEAL, "gad7": BLUE, "pcl5": PURPLE, "pansi_neg": ORANGE}
WITHOUT, BAND = "#bfbfb8", "#edf1f0"
TEXT, MUTED, GRID, AXIS = "#1d1f21", "#6b7178", "#e6e8eb", "#b8bdc3"
DPI = 200
SHOWN = {"note": 60, "baseline survey": 100}   # Figure 1B draws a band with at least this many people


def style() -> None:
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
                         "axes.labelweight": "bold", "axes.edgecolor": AXIS, "axes.labelcolor": TEXT,
                         "text.color": TEXT, "xtick.color": TEXT, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                         "grid.linewidth": 0.8, "legend.frameon": False, "savefig.facecolor": "white",
                         "figure.facecolor": "white"})


def read(folder: Path, name: str) -> pd.DataFrame | None:
    path = folder / name
    return pd.read_csv(path) if path.exists() else None


def short(value: float) -> str:
    """.14, -.05: two decimals without the leading zero."""
    return "–" if pd.isna(value) else f"{value:.2f}".replace("0.", ".", 1)


def spread(values, gap: float) -> np.ndarray:
    """Label heights at least `gap` apart, in the order of the values."""
    out = np.asarray(values, dtype=float)
    order = np.argsort(out)
    for below, above in zip(order, order[1:]):
        out[above] = max(out[above], out[below] + gap)
    return out


def bars(ax, x, rows, color, width, label) -> None:
    """Bars with 95% CI whiskers and the value above each whisker."""
    ax.bar(x, rows["value"], width, color=color, edgecolor="white", linewidth=1, label=label, zorder=2)
    ax.errorbar(x, rows["value"], yerr=[rows["value"] - rows["lo"], rows["hi"] - rows["value"]], fmt="none",
                ecolor=TEXT, elinewidth=0.8, capsize=2, zorder=3)
    for xi, (value, hi) in zip(x, zip(rows["value"], rows["hi"])):
        if pd.notna(value):
            ax.annotate(short(value), (xi, np.nanmax([hi, value, 0])), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=MUTED)


def square(ax, top: float) -> None:
    """Same scale on x and y, both from 0 to `top`."""
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal", adjustable="box")
    locator = MaxNLocator(5, integer=True)
    ax.xaxis.set_major_locator(locator)
    ax.yaxis.set_major_locator(locator)


def draw_fit(ax, fit: dict, low: float, high: float) -> None:
    """The least-squares line from low to high, with its 95% confidence band."""
    x = np.linspace(low, high, 50)
    y, half = stats.band(fit, x)
    ax.fill_between(x, y - half, y + half, color=TEXT, alpha=0.12, linewidth=0, zorder=1)
    ax.plot(x, y, color=TEXT, linewidth=1.2, zorder=2)


def r_lines(ax, concurrent: pd.DataFrame | None, q: str) -> None:
    """r, demographics-adjusted r and n under the panel, at config.PRIMARY_VERSION."""
    if concurrent is None:
        return
    r = concurrent[(concurrent["version"] == config.PRIMARY_VERSION) & (concurrent["questionnaire"] == q)
                   & (concurrent["score"] == "item sum")]
    if not len(r):
        return
    r = r.iloc[0]
    lines = [(f"r = {short(r['r'])} [{short(r['lo'])}, {short(r['hi'])}]", TEXT, "normal"),
             (f"adjusted r = {short(r['r_adjusted'])} [{short(r['lo_adjusted'])}, {short(r['hi_adjusted'])}]", TEAL,
              "bold"),
             (f"n = {r['n']:.0f}", MUTED, "normal")]
    for i, (text, color, weight) in enumerate(lines):
        ax.annotate(text, (0.5, 0), xycoords="axes fraction", xytext=(0, -36 - 11 * i), textcoords="offset points",
                    ha="center", va="top", color=color, fontweight=weight, fontsize=7.5)


def save(fig, data: pd.DataFrame, results: Path, name: str) -> None:
    fig.savefig(results / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(results / f"{name}_data.csv", index=False)


def figure1(prediction: pd.DataFrame, results: Path) -> None:
    data = prediction[prediction["covariates"] == "+ demographics"].copy()
    fig, axes = plt.subplots(1, len(WAVES), figsize=(10, 3.6), sharey=True)
    position = np.arange(len(QUESTIONNAIRES))
    for ax, (wave, title) in zip(axes, WAVES.items()):
        here = data[data["wave"] == wave]
        for offset, (sample, color) in zip((-0.18, 0.18), zip(SAMPLES, (TEAL, PURPLE))):
            rows = here[here["sample"] == sample].set_index("questionnaire").reindex(list(QUESTIONNAIRES))
            bars(ax, position + offset, rows.rename(columns={"r": "value"}), color, 0.34, SAMPLES[sample])
        n = here.pivot(index="questionnaire", columns="sample", values="n").reindex(index=list(QUESTIONNAIRES),
                                                                                   columns=list(SAMPLES))
        ticks = [f"{name}\nn = " + " / ".join("–" if pd.isna(v) else f"{v:.0f}" for v in n.loc[q])
                 for q, name in QUESTIONNAIRES.items()]
        ax.set_xticks(position, ticks)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title)
    axes[0].set_ylabel("Partial r")
    axes[-1].legend(loc="upper right")
    axes[0].margins(y=0.15)
    fig.tight_layout()
    save(fig, data, results, "figure1")


def figure1b(horizon: pd.DataFrame, results: Path) -> None:
    edges = [low for low, _ in config.HORIZON_BANDS.values()][1:]
    middles = [(low + (high if high is not None else low + 28)) / 2 / 7 for low, high in config.HORIZON_BANDS.values()]
    data = horizon[horizon["n"] >= horizon["line"].map(SHOWN)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
    for ax, (q, name) in zip(axes.ravel(), QUESTIONNAIRES.items()):
        note = data[(data["questionnaire"] == q) & (data["line"] == "note")].sort_values("median_weeks")
        ax.fill_between(note["median_weeks"], note["lo"], note["hi"], color=BLUE, alpha=0.18, linewidth=0, zorder=1)
        ax.plot(note["median_weeks"], note["r"], "-o", color=BLUE, markersize=4, zorder=3, label="Note")
        base = data[(data["questionnaire"] == q) & (data["line"] == "baseline survey")]
        ax.errorbar(base["median_weeks"], base["r"], yerr=[base["r"] - base["lo"], base["hi"] - base["r"]], fmt="o",
                    color=MUTED, markersize=4, elinewidth=1.2, zorder=2, label="Baseline survey")
        for x, hi, n in zip(base["median_weeks"], base["hi"], base["n"]):
            ax.annotate(f"n = {n:.0f}", (x, hi), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7, color=MUTED)
        counts = horizon[(horizon["questionnaire"] == q) & (horizon["line"] == "note")].set_index("band")["n"]
        ax.set_xticks(middles, list(config.HORIZON_BANDS))
        for x, band in zip(middles, config.HORIZON_BANDS):
            ax.annotate(f"n = {counts.get(band, 0):.0f}", (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -18),
                        textcoords="offset points", ha="center", va="top", fontsize=7, color=MUTED)
        for edge in edges:
            ax.axvline(edge / 7, color=GRID, linewidth=0.8, zorder=0)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xlim(0, max(middles[-1], data["median_weeks"].max()) + 2)
        ax.tick_params(axis="x", length=0, labelbottom=True)
        ax.set_title(name)
    fig.supylabel("Partial r", fontsize=9, fontweight="bold")
    fig.supxlabel("Weeks to the later survey", fontsize=9, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(h_pad=2.5)
    save(fig, data, results, "figure1b")


def figure2(bins: pd.DataFrame, concurrent: pd.DataFrame | None, results: Path) -> None:
    fig, axes = plt.subplots(1, len(QUESTIONNAIRES), figsize=(10, 3.4))
    for ax, (q, name) in zip(axes, QUESTIONNAIRES.items()):
        rows = bins[bins["questionnaire"] == q]
        if len(rows):
            fit = {key: rows[f"fit_{key}"].iloc[0] for key in ("intercept", "slope", "x_mean", "x_ss", "residual_sd")}
            draw_fit(ax, fit | {"n": rows["n"].sum()}, rows["self_report"].min(), rows["self_report"].max())
            ax.errorbar(rows["self_report"], rows["llm"], yerr=[rows["llm"] - rows["llm_lo"],
                                                                 rows["llm_hi"] - rows["llm"]],
                        fmt="o", color=TEAL, ecolor=TEAL, elinewidth=1, capsize=0, markersize=4.5,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=3)
            square(ax, 1.05 * max(rows["self_report"].max(), rows["llm_hi"].max()))
        ax.set_title(name)
        ax.set_xlabel("Self-report")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        r_lines(ax, concurrent, q)
    axes[0].set_ylabel("LLM score")
    fig.tight_layout()
    save(fig, bins, results, "figure2")


def figure2_points(inputs: Path, outputs: Path, concurrent: pd.DataFrame | None) -> None:
    """Figure 2 with one dot per person (jittered sideways) and the least-squares line fitted to the dots, from the
    lowest to the highest self-report. Participant-level: written to the outputs folder, never to results."""
    step06 = importlib.import_module("06_concurrent_validity")
    tables = read_inputs(inputs, ["participants", "llm_items", "llm_global"])
    sample = pd.read_csv(outputs / "sample.csv", dtype={"person": str, "visit": str}, keep_default_na=False,
                         na_values=[""])
    fig, axes = plt.subplots(1, len(QUESTIONNAIRES), figsize=(10, 3.4))
    people = step06.pairs(sample, tables)
    for ax, (q, name) in zip(axes, QUESTIONNAIRES.items()):
        both = people.get(q, pd.DataFrame(columns=["own", "llm"]))
        if len(both) > 2:
            jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(both))    # whole-number scores stack otherwise
            ax.scatter(both["own"] + jitter, both["llm"], s=6, color=TEAL, alpha=0.3, linewidths=0, zorder=2)
            if both["own"].nunique() > 1:
                draw_fit(ax, stats.line(both["own"], both["llm"]), both["own"].min(), both["own"].max())
            square(ax, 1.05 * max(both["own"].max(), both["llm"].max()))
        ax.set_title(name)
        ax.set_xlabel("Self-report")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        r_lines(ax, concurrent, q)
    axes[0].set_ylabel("LLM score")
    fig.tight_layout()
    fig.savefig(outputs / "figure2_points.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def figure3(concurrent: pd.DataFrame, results: Path) -> None:
    data = concurrent[concurrent["score"] == "item sum"][["version", "questionnaire", "n", "r", "lo", "hi"]]
    fig, (ax, side) = plt.subplots(1, 2, figsize=(10.5, 3.8), width_ratios=(3.2, 1.3))
    primary = list(VERSIONS).index(config.PRIMARY_VERSION)
    ax.axvspan(primary - 0.3, primary + 0.3, color=BAND, zorder=0)
    ax.text(primary, 1.01, "Primary", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
            color=MUTED, clip_on=False)                     # just above the axes, clear of any interval
    ends = []
    for offset, (q, name) in zip((-0.06, -0.02, 0.02, 0.06), QUESTIONNAIRES.items()):
        rows = data[data["questionnaire"] == q].set_index("version").reindex(list(VERSIONS))
        x = np.arange(len(VERSIONS)) + offset
        ax.errorbar(x, rows["r"], yerr=[rows["r"] - rows["lo"], rows["hi"] - rows["r"]], color=LINES[q],
                    ecolor=LINES[q], elinewidth=0.8, capsize=2, marker="o", markersize=3.5, linewidth=1.5, zorder=3)
        if rows["r"].notna().iloc[-1]:
            ends.append((name, rows["r"].iloc[-1], LINES[q]))
    low, high = min(ax.get_ylim()[0], 0), max(ax.get_ylim()[1], 0.8)
    ax.set_ylim(low, high)                                  # 0 to 0.8, wider only if an interval goes past them
    for (name, _, color), y in zip(ends, spread([y for _, y, _ in ends], 0.045 * (high - low))):
        ax.annotate(name, (len(VERSIONS) - 0.8, y), va="center", color=color, fontweight="bold",
                    annotation_clip=False)
    ax.set_xticks(range(len(VERSIONS)), VERSIONS.values())
    ax.set_ylabel("r with baseline self-report")
    side.axis("off")
    by = data.pivot(index="questionnaire", columns="version", values="r").reindex(columns=["raw",
                                                                                       config.PRIMARY_VERSION])
    cells = [[name, *(short(v).replace("-", "\u2212") for v in (by.loc[q, "raw"], by.loc[q, config.PRIMARY_VERSION],
                                                            by.loc[q, config.PRIMARY_VERSION] - by.loc[q, "raw"]))]
             for q, name in QUESTIONNAIRES.items() if q in by.index]
    table = side.table(cells or [["", "", "", ""]], colLabels=["", "Raw\nnote", "Primary", "Change"], loc="center", edges="open",
                       cellLoc="right", colWidths=[0.4, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.6)
    last = max(row for row, _ in table.get_celld())
    for (row, column), cell in table.get_celld().items():
        cell.set_text_props(fontweight="bold" if row == 0 else "normal")
        if column == 0:
            cell.set_text_props(ha="left")
        if row in (0, last):                                # rules under the header and below the last row
            cell.visible_edges = "B"
            cell.set_linewidth(0.8)
    fig.tight_layout()
    save(fig, data, results, "figure3")


def figure4(ideation: pd.DataFrame, results: Path) -> None:
    groups = {"all": "All participants", "no ideation at baseline": "No ideation at baseline"}
    data = ideation.copy()
    data = data.sort_values(["group", "wave"], key=lambda c: c.map({**{g: i for i, g in enumerate(groups)},
                                                                      **{w: i for i, w in enumerate(WAVES)}}))
    data["label"] = (data["group"].map(groups) + ", " + data["wave"].map(WAVES).str.lower() + "\n("
                     + data["events"].map("{:.0f}".format) + " events of " + data["n"].map("{:.0f}".format) + ")")
    data = data.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(data) + 1.4))
    y = np.arange(len(data))
    ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    ax.annotate("Chance", (0.5, 1), xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                ha="center", color=MUTED)
    ax.hlines(y, data["auc_without"], data["auc_with"], color=WITHOUT, linewidth=1.5, zorder=2)
    ax.scatter(data["auc_without"], y, s=36, color=WITHOUT, zorder=3,
               label="Baseline PANSI + demographics (top rows) or demographics only (bottom rows)")
    ax.scatter(data["auc_with"], y, s=36, color=BLUE, zorder=3, label="With LLM rating added")
    for i, row in data.iterrows():
        with_right = not row["auc_with"] < row["auc_without"]
        star = "*" if pd.notna(row["lrt_p"]) and row["lrt_p"] < 0.05 else ""
        for value, text, color, right in ((row["auc_with"], short(row["auc_with"]) + star, TEXT, with_right),
                                          (row["auc_without"], short(row["auc_without"]), MUTED, not with_right)):
            if pd.notna(value):
                ax.annotate(text, (value, i), xytext=(7 if right else -7, 0), textcoords="offset points",
                            ha="left" if right else "right", va="center", color=color)
    ax.set_yticks(y, data["label"])
    ax.set_ylim(-0.6, len(data) - 0.4)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.spines["left"].set_visible(False)
    values = data[["auc_without", "auc_with"]].stack()
    ax.set_xlim(min(0.4, values.min() - 0.03), max(0.9, values.max() + 0.03))
    ax.set_xlabel("Cross-validated AUC for any suicidal ideation", fontweight="normal")
    ax.grid(False)
    fig.tight_layout()
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(ax.get_position().x0, 0))
    save(fig, data.drop(columns="label").iloc[::-1], results, "figure4")


def efigure1(agreement: pd.DataFrame, interaction: pd.DataFrame, results: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    position = np.arange(len(QUESTIONNAIRES))
    for offset, (note_type, color) in zip((-0.18, 0.18), zip(("ambient AI", "traditional"), (TEAL, PURPLE))):
        rows = agreement[agreement["note_type"] == note_type].set_index("questionnaire").reindex(list(QUESTIONNAIRES))
        bars(left, position + offset, rows.rename(columns={"r": "value"}), color, 0.34,
             note_type[:1].upper() + note_type[1:])
    left.set_xticks(position, QUESTIONNAIRES.values())
    left.set_ylabel("Partial r")
    left.set_title("Agreement with baseline self-report")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)
    for offset, (wave, color) in zip((-0.18, 0.18), zip(WAVES, (TEAL, PURPLE))):
        rows = interaction[interaction["wave"] == wave].set_index("questionnaire").reindex(list(QUESTIONNAIRES))
        bars(right, position + offset, rows.rename(columns={"coef": "value"}), color, 0.34, WAVES[wave])
    right.axhline(0, color=MUTED, linewidth=0.8)
    right.set_xticks(position, QUESTIONNAIRES.values())
    right.set_ylabel("Score x ambient (SD)")
    right.set_title("Difference in prediction by note type")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)
    fig.tight_layout()
    data = pd.concat([agreement.assign(result="agreement"), interaction.assign(result="interaction")])
    save(fig, data, results, "efigure1")


def r_text(row) -> str:
    return f"{row['r']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]"


def tables(table1: pd.DataFrame | None, concurrent: pd.DataFrame | None) -> str:
    lines = []
    if table1 is not None:
        rows = table1[table1["sample"] == "analysis"].fillna({"category": ""}).set_index(["characteristic", "category"])
        lines += ["| Characteristic | Value |", "|---|---|"]
        lines.append(f"| Participants | {rows.loc[('Participants', ''), 'n'] if ('Participants', '') in rows.index else ''} |")
        for name in ["Age, y", *[f"Baseline {n}" for n in QUESTIONNAIRES.values()], "Note length, words"]:
            if (name, "") in rows.index:
                row = rows.loc[(name, "")]
                lines.append(f"| {name}, mean (SD) | {row['mean']:.1f} ({row['sd']:.1f}) |")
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
                    help="also draw Figure 2 with every person's point into the outputs folder, from this input folder")
    a = ap.parse_args()
    if a.points and a.outputs.resolve() == a.results.resolve():
        ap.error("--points writes a participant-level figure: the results folder must differ from the outputs folder")
    a.results.mkdir(parents=True, exist_ok=True)
    style()
    found = {name: read(a.outputs, f"{name}.csv") for name in
             ("table1", "concurrent", "concurrent_bins", "prediction", "horizon", "ideation", "ambient_agreement",
              "ambient_interaction")}
    if found["prediction"] is not None:
        figure1(found["prediction"], a.results)
    if found["horizon"] is not None:
        figure1b(found["horizon"], a.results)
    if found["concurrent_bins"] is not None:
        figure2(found["concurrent_bins"], found["concurrent"], a.results)
    if found["concurrent"] is not None:
        figure3(found["concurrent"], a.results)
    if found["ideation"] is not None:
        figure4(found["ideation"], a.results)
    if found["ambient_agreement"] is not None and found["ambient_interaction"] is not None:
        efigure1(found["ambient_agreement"], found["ambient_interaction"], a.results)
    if a.points:
        figure2_points(a.points, a.outputs, found["concurrent"])
    (a.results / "tables.md").write_text(tables(found["table1"], found["concurrent"]))
    print("\n".join(sorted(path.name for path in a.results.iterdir())))


if __name__ == "__main__":
    main()
