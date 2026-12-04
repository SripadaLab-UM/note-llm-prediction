# SPDX-License-Identifier: GPL-3.0-or-later
"""Step 03: identifiers removed, giving the six note versions a language model rates (schema.VERSIONS).

    python 03_deidentify.py <input folder> <step 02 outputs> <output folder>

The identifiers in deid_spans.csv were found in each raw note by a de-identification model; every occurrence of
each is replaced by [REDACTED] in llm_rules (giving llm_rules_deid) and no_assessment (no_assessment_deid).

Writes to the output folder:
    rated_notes.csv      person, visit, version, text: the six rated versions
    deidentification.csv  per de-identified version: notes with an identifier removed, and notes
"""
import argparse
from pathlib import Path

import pandas as pd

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
    a = ap.parse_args()
    spans = read_inputs(a.inputs, ["deid_spans"])["deid_spans"]
    versions = pd.read_csv(a.step02 / "note_versions.csv", dtype=str, keep_default_na=False)
    rated, counts = build(versions, spans)
    a.outputs.mkdir(parents=True, exist_ok=True)
    rated.to_csv(a.outputs / "rated_notes.csv", index=False)
    counts.to_csv(a.outputs / "deidentification.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
