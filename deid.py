# SPDX-License-Identifier: GPL-3.0-or-later
"""Identifiers found by OpenAI Privacy Filter (config.DEID_MODEL; open weights, run locally on CPU)."""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import llm

SPAN_COLUMNS = ["person", "visit", "span_order", "text"]   # as deid_spans.csv
READ_COLUMNS = ["person", "visit", "identifiers", "note_sha256"]  # notes the filter has read
EXPERT_WEIGHTS = ("mlp1_weight", "mlp1_bias", "mlp2_weight", "mlp2_bias")

_filter = None


def identifiers(spans) -> list[str]:
    """The distinct non-blank texts of the detected spans, longest first, ties in alphabetical order."""
    return sorted({s.text for s in spans if s.text and s.text.strip()}, key=lambda t: (-len(t), t))


def load(checkpoint: Path):
    """The filter on CPU, weights in float32 except the expert matrices (bfloat16, as stored)."""
    from opf import OPF
    found = OPF(model=str(checkpoint), device="cpu")
    for name, p in found.get_runtime().model.named_parameters():
        if not name.endswith(EXPERT_WEIGHTS):
            p.data = p.data.float()
    return found


def _start(checkpoint: Path, threads: int) -> None:
    global _filter
    import torch
    torch.set_num_threads(threads)
    _filter = load(checkpoint)


def _read(job: tuple[str, str, str]) -> tuple[str, str, list[str]]:
    person, visit, text = job
    return person, visit, identifiers(_filter.redact(text).detected_spans)


def replace_csv(rows: pd.DataFrame, path: Path) -> None:
    """Write rows to path in one step: a stop leaves either the old file or the new one, never part of it."""
    part = path.with_name(path.name + ".part")
    rows.to_csv(part, index=False)
    os.replace(part, path)


def find_each(notes: pd.DataFrame, checkpoint: Path | None, spans_file: Path, read_file: Path, workers: int = 1,
              read=None, pool=ProcessPoolExecutor) -> pd.DataFrame:
    """The identifiers in each note (person, visit, text) in the deid_spans.csv format. Each note's identifiers are
    appended to spans_file, and the note with the SHA-256 of its text to read_file, as it is read; a rerun skips notes
    read before with the same text. `read` replaces the filter and `pool` the process pool (tests)."""
    for path, columns in ((spans_file, SPAN_COLUMNS), (read_file, READ_COLUMNS)):
        if not path.exists():
            pd.DataFrame(columns=columns).to_csv(path, index=False)
    before = pd.read_csv(read_file, dtype=str, keep_default_na=False).reindex(columns=READ_COLUMNS, fill_value="")
    known = dict(zip(zip(before["person"], before["visit"]), before["note_sha256"]))
    jobs = [(p, v, t) for p, v, t in zip(notes["person"], notes["visit"], notes["text"])
            if known.get((p, v)) != llm.sha256(t)]
    again = {(p, v) for p, v, _ in jobs}
    if jobs:   # drop what is read again; read_file first, so a stop between the two only means more to read
        for path, columns in ((read_file, READ_COLUMNS), (spans_file, SPAN_COLUMNS)):
            rows = before if path == read_file else pd.read_csv(path, dtype=str, keep_default_na=False)
            rows = rows[pd.Series([k not in again for k in zip(rows["person"], rows["visit"])], rows.index,
                                  dtype=bool)]
            replace_csv(rows[columns], path)
    print(f"de-identification: {len(jobs)} notes to read ({len(notes) - len(jobs)} read before)", flush=True)
    start = time.time()
    sha = {(p, v): llm.sha256(t) for p, v, t in jobs}

    def keep(k: int, person: str, visit: str, found: list[str]) -> None:
        rows = [(person, visit, order, text) for order, text in enumerate(found, 1)]
        pd.DataFrame(rows, columns=SPAN_COLUMNS).to_csv(spans_file, mode="a", header=False, index=False)
        pd.DataFrame([(person, visit, len(found), sha[(person, visit)])], columns=READ_COLUMNS).to_csv(
            read_file, mode="a", header=False, index=False)
        if k % 50 == 0 or k == len(jobs):
            minutes = (time.time() - start) / 60
            print(f"de-identification: {k}/{len(jobs)} notes, {minutes:.1f} min", flush=True)

    if read is not None:
        for k, (person, visit, text) in enumerate(jobs, 1):
            keep(k, person, visit, identifiers(read(text)))
    elif jobs:
        threads = max(1, (os.cpu_count() or 1) // workers)
        with pool(workers, initializer=_start, initargs=(checkpoint, threads)) as running:
            for k, result in enumerate(running.map(_read, jobs), 1):
                keep(k, *result)
    spans = pd.read_csv(spans_file, dtype=str, keep_default_na=False)
    wanted = set(zip(notes["person"], notes["visit"]))
    spans = spans[pd.Series([k in wanted for k in zip(spans["person"], spans["visit"])], spans.index, dtype=bool)]
    return spans.astype({"span_order": int}).reset_index(drop=True)
