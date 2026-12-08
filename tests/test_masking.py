# SPDX-License-Identifier: GPL-3.0-or-later
import importlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import config
import deid
import llm
import masking
from inputs import InputError, read_inputs

step02 = importlib.import_module("02_mask_notes")
step03 = importlib.import_module("03_deidentify")
first = importlib.import_module("01_build_sample")


def reply(*pieces, before=""):
    return json.dumps({"removals": [{"before": before, "text": p} for p in pieces]})


def test_regex_version_removes_the_number_after_a_name():
    assert masking.regex_version("PHQ-9: 14 today, GAD-7 score of 12 (moderate)") == \
        "PHQ-9: [score removed] today, GAD-7 score of [score removed])"


def test_rules_version_removes_results_and_keeps_guides_and_history():
    text = ("PHQ-9 Total 14 (moderate). Little interest or pleasure in doing things: Several days. "
            "Scoring: 0-4 minimal, 5-9 mild, 10-14 moderate. Started sertraline 50 mg 3 weeks ago.")
    out = masking.rules_version(text)
    assert "14 (moderate)" not in out and "Several days" not in out
    assert "0-4 minimal, 5-9 mild, 10-14 moderate" in out and "sertraline 50 mg 3 weeks ago" in out


def test_use_reply_statuses():
    text = "Mood low. PHQ-9 score 18 today. Sleep poor."
    assert masking.use_reply(text, reply("18", before="PHQ-9 score")) == (
        "Mood low. PHQ-9 score [score removed] today. Sleep poor.", "ok")
    assert masking.use_reply(text, reply("18", "not in the note at all", before="PHQ-9 score"))[1] == "some not found"
    assert masking.use_reply(text, reply("not in the note at all")) == (None, "none found")
    for bad in ("", None, float("nan"), pd.NA, "not json", json.dumps({"other": []}), "[1, 2]"):
        assert masking.use_reply(text, bad) == (None, "unusable")
    assert masking.use_reply(text, reply()) == (text, "ok")


def test_unusable_scores_reply_falls_back_to_the_rules_applied_twice():
    raw = "PHQ-9 score of 14/27. Feels down."
    rules_twice = masking.rules_version(masking.rules_version(raw))
    assert masking.llm_rules_version(raw, "not json") == (rules_twice, "unusable")


def test_unusable_assessment_reply_removes_whole_conclusion_blocks():
    text = "Reports poor sleep. Assessment: depressive symptoms improving, continue therapy."
    out, status = masking.no_assessment_version(text, "")
    assert status == "unusable" and "improving" not in out and "Reports poor sleep." in out
    kept, _ = masking.no_assessment_version(text, reply())
    assert "improving" in kept


def test_assessment_pass_never_removes_a_questionnaire_name():
    text = "Plan: recheck PHQ-9 next visit."
    out, status = masking.no_assessment_version(text, reply("recheck PHQ-9 next visit", before="Plan:"))
    assert status == "ok" and "PHQ-9" in out and "[removed]" in out


def test_remove_identifiers_longest_first_whole_words():
    out = masking.remove_identifiers("Dr. Jane Smith saw Janet and Jane; seen 3/4.", ["Jane", "Jane Smith", "3/4", "."])
    assert out == "Dr. [REDACTED] saw Janet and [REDACTED]; seen [REDACTED]."


@pytest.fixture(scope="module")
def notes_and_replies(synthetic_folder, tmp_path_factory):
    tables = read_inputs(synthetic_folder)
    sample, index_notes, _ = first.build(tables)
    index_notes = index_notes[index_notes["person"].isin(sample.loc[sample["eligible"], "person"])]
    return index_notes, tables["mask_replies"], tables["deid_spans"]


def test_step02_uses_stored_replies_whose_prompts_match(notes_and_replies):
    index_notes, stored, _ = notes_and_replies
    versions, counts, called = step02.build(index_notes, stored)
    assert called.empty
    assert set(versions["version"]) == {"raw", "regex", "rules", "llm_rules", "no_assessment"}
    assert len(versions) == 5 * len(index_notes)
    assert counts.groupby("pass")["n"].sum().eq(len(index_notes)).all()


def test_step02_stops_on_a_changed_prompt_or_a_missing_reply(notes_and_replies, monkeypatch):
    index_notes, stored, _ = notes_and_replies
    changed = stored.copy()
    changed.loc[changed.index[0], "prompt_sha256"] = "0" * 64
    first_person = changed.loc[changed.index[0], "person"]
    if first_person in set(index_notes["person"]):
        with pytest.raises(InputError, match="another prompt"):
            step02.build(index_notes, changed)
    without = stored[stored["person"] != index_notes["person"].iloc[0]]
    with pytest.raises(InputError, match="no 'scores' reply for 1 notes"):
        step02.build(index_notes, without)
    asked = []
    monkeypatch.setattr(llm, "chat", lambda model, messages, effort, fmt=None: asked.append(model) or reply())
    versions, _, called = step02.build(index_notes, without, call=True)
    assert asked == [config.MASK_MODEL] * 2 and list(called["pass"]) == ["scores", "assessment"]
    assert called["prompt_sha256"].iloc[0] == llm.sha256(masking.scores_prompt(index_notes["text"].iloc[0]))
    assert len(versions) == 5 * len(index_notes)


def test_step03_removes_identifiers_from_two_versions(notes_and_replies):
    index_notes, stored, spans = notes_and_replies
    versions, _, _ = step02.build(index_notes, stored)
    rated, counts = step03.build(versions, spans)
    assert list(rated["version"].unique()) == ["raw", "regex", "rules", "llm_rules", "llm_rules_deid",
                                               "no_assessment_deid"]
    wide = rated.pivot(index=["person", "visit"], columns="version", values="text")
    with_spans = spans.set_index(["person", "visit"]).index.intersection(wide.index)
    assert (wide.loc[with_spans, "llm_rules_deid"] != wide.loc[with_spans, "llm_rules"]).any()
    others = wide.index.difference(with_spans)
    assert (wide.loc[others, "llm_rules_deid"] == wide.loc[others, "llm_rules"]).all()
    assert set(counts["n"]) == {len(index_notes)}


def test_step02_stops_on_a_failed_call_after_saving_the_others_and_resumes(notes_and_replies, tmp_path, monkeypatch):
    index_notes, stored, _ = notes_and_replies
    two = list(index_notes["person"].iloc[:2])
    without = stored[~stored["person"].isin(two)]
    save = tmp_path / "mask_replies_called.csv"
    asked = []

    def first_only(model, messages, effort, fmt=None):
        asked.append(messages[0]["content"])
        if len(asked) > 1:
            raise ConnectionError("lost")
        return reply()
    monkeypatch.setattr(config, "RETRY_WAIT", 0)
    monkeypatch.setattr(llm, "chat", first_only)
    with pytest.raises(InputError, match="1 'scores' calls failed"):
        step02.build(index_notes, without, call=True, save=save)
    saved = pd.read_csv(save, dtype=str, keep_default_na=False, na_values=[""])
    assert len(saved) == 1 and len(asked) == 1 + 1 + config.CALL_RETRIES
    asked.clear()
    monkeypatch.setattr(llm, "chat", lambda model, messages, effort, fmt=None: asked.append(1) or reply())
    versions, _, _ = step02.build(index_notes, pd.concat([without, saved], ignore_index=True), call=True,
                                       save=save)
    assert len(asked) == 1 + 2 and len(versions) == 5 * len(index_notes)
    assert len(pd.read_csv(save)) == 1 + 3


class Span:
    def __init__(self, text):
        self.text = text


def test_identifiers_are_distinct_nonblank_longest_first():
    found = [Span("Jane"), Span("Ann Arbor"), Span(" "), Span("Jane"), Span("Bob"), Span("Amy"), Span("")]
    assert deid.identifiers(found) == ["Ann Arbor", "Jane", "Amy", "Bob"]


def test_find_each_saves_each_note_and_resumes(tmp_path):
    notes = pd.DataFrame({"person": ["S1", "S2", "S3"], "visit": ["V1", "V1", "V1"],
                          "text": ["Seen by Dr. Jane Smith on 3/4.", "No names here.", "Call Bob at 555-0100."]})
    names = {"Jane Smith": 1, "3/4": 1, "Bob": 1, "555-0100": 1}
    read = lambda text: [Span(n) for n in names if n in text]
    spans_file, read_file = tmp_path / "spans.csv", tmp_path / "read.csv"
    first_two = deid.find_each(notes.iloc[:2], None, spans_file, read_file, read=read)
    assert list(first_two.columns) == deid.SPAN_COLUMNS
    assert first_two["text"].tolist() == ["Jane Smith", "3/4"] and first_two["span_order"].tolist() == [1, 2]
    asked = []
    spans = deid.find_each(notes, None, spans_file, read_file, read=lambda text: asked.append(text) or read(text))
    assert asked == [notes["text"].iloc[2]]                       # the note without identifiers is not read again
    assert spans.groupby("person")["text"].agg(list).to_dict() == {"S1": ["Jane Smith", "3/4"],
                                                                   "S3": ["555-0100", "Bob"]}
    assert pd.read_csv(read_file)["identifiers"].tolist() == [2, 0, 2]


def test_find_each_spans_feed_step03(notes_and_replies, tmp_path):
    index_notes, stored, _ = notes_and_replies
    versions, _, _ = step02.build(index_notes, stored)
    raw = versions[versions["version"] == "raw"]
    word = raw["text"].iloc[0].split()[0]
    spans = deid.find_each(raw, None, tmp_path / "s.csv", tmp_path / "r.csv",
                           read=lambda text: [Span(word)] if word in text else [])
    rated, counts = step03.build(versions, spans)
    first = rated[(rated["person"] == raw["person"].iloc[0]) & (rated["version"] == "llm_rules_deid")]["text"].iloc[0]
    assert word not in first.split() and counts["notes_changed"].ge(1).all()


BODY = ('Reports low mood most days for the past month, poor sleep with early waking, reduced appetite and trouble '
        'concentrating at work. Denies current suicidal ideation, intent or plan. Some passive thoughts last week. '
        'Drinks 2-3 beers on weekends. No drug use. Medications reviewed; sertraline 100 mg daily, tolerating well. '
        "Mental status: alert, oriented, good eye contact, mood 'down', affect constricted, thought process linear. "
        'Plan: continue sertraline, start CBT, sleep hygiene discussed, safety plan reviewed. ')
STUDY_SPANS = [   # (note head, copies of BODY, note tail, spans found by the code that de-identified the study)
    (('Patient: Sam Kowalski, 39 yo, MRN 91991861, seen 2/12/2025 at the Briarwood Health Center. Referred by Dr. '
      'Priya Schmidt (765-555-8815). '),
     2,
     (' Lives with partner Carlos at 4277 Main St, Ann Arbor, MI 48111. Works at Meijer. Email '
      'samkowalski@example.com. Follow up 12/27/2025 with Sam Smith, LMSW.'),
     [('private_person', 9, 21),
      ('account_number', 30, 42),
      ('private_date', 49, 58),
      ('private_person', 103, 120),
      ('private_phone', 122, 134),
      ('private_person', 1179, 1185),
      ('private_address', 1189, 1222),
      ('private_email', 1247, 1270),
      ('private_person', 1298, 1307)]),
    (('Patient: Sam Schmidt, 37 yo, MRN 81862359, seen 12/14/2024 at the UH South. Referred by Dr. Olga Jones '
      '(693-555-7366). '),
     3,
     (' Lives with partner Olga at 3836 Main St, Ann Arbor, MI 48194. Works at Domino. Email '
      'samschmidt@example.com. Follow up 5/17/2024 with Olga Okafor, LMSW.'),
     [('private_person', 9, 20),
      ('account_number', 29, 41),
      ('private_date', 48, 58),
      ('private_person', 88, 102),
      ('private_phone', 104, 116),
      ('private_person', 1672, 1676),
      ('private_address', 1680, 1713),
      ('private_email', 1738, 1760),
      ('private_date', 1772, 1781),
      ('private_person', 1787, 1798)]),
    (('Patient: Tom Brown, 20 yo, MRN 14357440, seen 8/25/2024 at the Briarwood Health Center. Referred by Dr. '
      'Jane Jones (845-555-6306). '),
     1,
     (' Lives with partner Dana at 9007 Huron Pkwy, Chelsea, MI 48124. Works at Meijer. Email '
      'tombrown@example.com. Follow up 8/4/2024 with Jane Haddad, LMSW.'),
     [('private_person', 9, 18),
      ('account_number', 27, 39),
      ('private_date', 46, 55),
      ('private_person', 100, 114),
      ('private_phone', 116, 128),
      ('private_person', 662, 666),
      ('private_address', 670, 704),
      ('private_email', 729, 749),
      ('private_person', 775, 786)]),
]


def test_filter_finds_the_study_spans():
    """The filter as loaded here finds exactly the spans the study's de-identification found in these made-up notes
    (that code also replaced the model's expert layer; the model as shipped, all bfloat16, differs in 5 of 40 such
    notes). Runs only where opf and a Privacy Filter checkpoint (OPF_CHECKPOINT) are installed."""
    pytest.importorskip("opf")
    checkpoint = os.environ.get("OPF_CHECKPOINT")
    if not checkpoint:
        pytest.skip("OPF_CHECKPOINT not set")
    found = deid.load(checkpoint)
    for head, copies, tail, expected in STUDY_SPANS:
        spans = found.redact(head + BODY * copies + tail).detected_spans
        assert [(s.label, s.start, s.end) for s in spans] == expected

def test_find_each_without_any_identifiers(tmp_path):
    notes = pd.DataFrame({"person": ["S1"], "visit": ["V1"], "text": ["No names here."]})
    spans = deid.find_each(notes, None, tmp_path / "s.csv", tmp_path / "r.csv", read=lambda text: [])
    assert spans.empty and list(spans.columns) == deid.SPAN_COLUMNS


def test_find_each_reads_a_note_again_when_its_text_changed(tmp_path):
    notes = pd.DataFrame({"person": ["S1", "S2"], "visit": ["V1", "V1"],
                          "text": ["Seen by Jane Smith.", "Seen by Bob Jones."]})
    read = lambda text: [Span(n) for n in ("Jane Smith", "Bob Jones", "Amy Lee") if n in text]
    spans_file, read_file = tmp_path / "spans.csv", tmp_path / "read.csv"
    deid.find_each(notes, None, spans_file, read_file, read=read)
    changed = notes.assign(text=["Seen by Amy Lee.", "Seen by Bob Jones."])
    asked = []
    spans = deid.find_each(changed, None, spans_file, read_file, read=lambda t: asked.append(t) or read(t))
    assert asked == ["Seen by Amy Lee."]
    assert spans.groupby("person")["text"].agg(list).to_dict() == {"S1": ["Amy Lee"], "S2": ["Bob Jones"]}
    assert len(pd.read_csv(read_file)) == 2


def test_find_each_reads_again_notes_listed_without_a_hash(tmp_path):
    notes = pd.DataFrame({"person": ["S1"], "visit": ["V1"], "text": ["Seen by Jane Smith."]})
    pd.DataFrame({"person": ["S1"], "visit": ["V1"], "span_order": [1], "text": ["Old Name"]}).to_csv(
        tmp_path / "s.csv", index=False)
    pd.DataFrame({"person": ["S1"], "visit": ["V1"], "identifiers": [1]}).to_csv(tmp_path / "r.csv", index=False)
    spans = deid.find_each(notes, None, tmp_path / "s.csv", tmp_path / "r.csv", read=lambda t: [Span("Jane Smith")])
    assert spans["text"].tolist() == ["Jane Smith"]


class FakeFilter:
    def redact(self, text):
        return SimpleNamespace(detected_spans=[Span(w) for w in text.split() if w[:1].isupper()])


def test_find_each_through_the_worker_pool(tmp_path, monkeypatch):
    started = []

    def start(checkpoint, threads):
        started.append((checkpoint, threads))
        monkeypatch.setattr(deid, "_filter", FakeFilter())
    monkeypatch.setattr(deid, "_start", start)
    notes = pd.DataFrame({"person": ["S1", "S2"], "visit": ["V1", "V2"], "text": ["met Jane today", "no names"]})
    spans = deid.find_each(notes, Path("ckpt"), tmp_path / "s.csv", tmp_path / "r.csv", workers=2,
                           pool=ThreadPoolExecutor)
    assert started and started[0][0] == Path("ckpt")
    assert spans[["person", "span_order", "text"]].values.tolist() == [["S1", 1, "Jane"]]
    assert pd.read_csv(tmp_path / "r.csv")["identifiers"].tolist() == [1, 0]


def test_replace_csv_keeps_the_old_file_if_writing_stops(tmp_path, monkeypatch):
    path = tmp_path / "spans.csv"
    path.write_text("person,visit,span_order,text\nS1,V1,1,Jane Smith\n")
    real = pd.DataFrame.to_csv

    def stop(self, target, *args, **kwargs):
        Path(target).write_text("person,vis")
        raise KeyboardInterrupt
    monkeypatch.setattr(pd.DataFrame, "to_csv", stop)
    with pytest.raises(KeyboardInterrupt):
        deid.replace_csv(pd.DataFrame({"person": [], "visit": []}), path)
    monkeypatch.setattr(pd.DataFrame, "to_csv", real)
    assert path.read_text() == "person,visit,span_order,text\nS1,V1,1,Jane Smith\n"
