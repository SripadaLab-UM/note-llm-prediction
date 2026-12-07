# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 03: identifiers removed, giving the six note versions a language model rates (schema.VERSIONS).

    python 03_deidentify.py <input folder> <step 02 outputs> <output folder> [--run-filter <checkpoint>] [--workers N]

The identifiers in deid_spans.csv were found in each raw note by OpenAI Privacy Filter (config.DEID_MODEL); every
occurrence of each is replaced by [REDACTED] in llm_rules (giving llm_rules_deid) and no_assessment
(no_assessment_deid). --run-filter reads each raw note with the filter (checkpoint folder; requirements-deid.txt)
and uses its identifiers instead; a rerun into the same folder reads only the notes not yet read.

Writes to the output folder:
    rated_notes.csv         person, visit, version, text: the six rated versions
    deidentification.csv    per de-identified version: notes with an identifier removed, and notes
    deid_spans_found.csv    with --run-filter: the identifiers, in the deid_spans.csv format
    deid_notes_read.csv     with --run-filter: person, visit, identifiers: each note read
"""
import argparse
from pathlib import Path

import pandas as pd

import deid
import masking
import schema
from inputs import read_inputs

DEIDENTIFIED = {"llm_rules_deid": "llm_rules", "no_assessment_deid": "no_assessment"}


def build(versions: pd.DataFrame, spans: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rated versions (long format) and how many notes lost an identifier."""
    key = ["person", "visit"]
    found = spans.sort_values([*key, "span_order"]).groupby(key)["text"].agg(list)
    rated, counts = [versions[versions["version"].isin(schema.VERSIONS)]], []
    for name, source in DEIDENTIFIED.items():
        notes = versions[versions["version"] == source].set_index(key)["text"]
        done = pd.Series([masking.remove_identifiers(text, found.get(k, [])) for k, text in notes.items()],
                         notes.index, name="text")
        rated.append(done.reset_index().assign(version=name))
        counts.append((name, int((done != notes).sum()), len(notes)))
    rated = pd.concat(rated, ignore_index=True)[[*key, "version", "text"]]
    rated["version"] = pd.Categorical(rated["version"], schema.VERSIONS)
    rated = rated.sort_values([*key, "version"]).astype({"version": str}).reset_index(drop=True)
    return rated, pd.DataFrame(counts, columns=["version", "notes_changed", "n"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("step02", type=Path)
    ap.add_argument("outputs", type=Path)
    ap.add_argument("--run-filter", type=Path, metavar="CHECKPOINT", help="find identifiers with the filter")
    ap.add_argument("--workers", type=int, default=1, help="notes read at a time with --run-filter")
    a = ap.parse_args()
    versions = pd.read_csv(a.step02 / "note_versions.csv", dtype=str, keep_default_na=False)
    a.outputs.mkdir(parents=True, exist_ok=True)
    if a.run_filter:
        spans = deid.find_each(versions[versions["version"] == "raw"], a.run_filter,
                               a.outputs / "deid_spans_found.csv", a.outputs / "deid_notes_read.csv", a.workers)
    else:
        spans = read_inputs(a.inputs, ["deid_spans"])["deid_spans"]
    rated, counts = build(versions, spans)
    rated.to_csv(a.outputs / "rated_notes.csv", index=False)
    counts.to_csv(a.outputs / "deidentification.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
