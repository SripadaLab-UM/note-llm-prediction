# SPDX-License-Identifier: GPL-3.0-or-later
import importlib
import json
import threading
import time

import pandas as pd
import pytest

import config
import llm
import prompts
import schema
from inputs import InputError, read_inputs

first = importlib.import_module("01_build_sample")
step02 = importlib.import_module("02_mask_notes")
step03 = importlib.import_module("03_deidentify")
step04 = importlib.import_module("04_score_notes")


def test_item_prompt_lists_the_options_and_asks_one_item():
    text = prompts.item_prompt("pansi_neg", 3, "NOTE TEXT")
    assert "- None of the time\n- Very rarely\n" in text and "NOTE TEXT" in text
    assert text.count("PANSI question to answer:") == 1
    assert prompts.global_range("phq9") == (0, 27) and prompts.global_range("pansi_neg") == (8, 40)
    assert "from 0 (no depression at all) to 27" in prompts.global_prompt("phq9", "x")


def test_parse_choice_and_number():
    options = prompts.options("phq9")
    assert llm.parse_choice("not at all.", options) == "Not at all"
    assert llm.parse_choice("I'd say more than half the days", options) == "More than half the days"
    assert llm.parse_choice("Several days or nearly every day", options) is None
    assert llm.parse_choice("Rarely", options) is None
    assert [llm.parse_number(t, 0, 27) for t in ("12", " 12. ", "12.0", "x12", "28", "1 2")] == [12, 12, 12, None,
                                                                                                None, None]


@pytest.fixture(scope="module")
def rated_and_stored(synthetic_folder):
    tables = read_inputs(synthetic_folder)
    sample, index_notes, _ = first.build(tables)
    index_notes = index_notes[index_notes["person"].isin(sample.loc[sample["eligible"], "person"])]
    versions, _, _ = step02.build(index_notes, tables["mask_replies"])
    rated, _ = step03.build(versions, tables["deid_spans"])
    asked = set(sample.loc[sample["pcl5_asked_baseline"] == 1, "person"])
    return rated, {"items": tables["llm_items"], "global": tables["llm_global"]}, asked


def test_step04_finds_every_answer_with_its_prompt(rated_and_stored):
    rated, stored, asked = rated_and_stored
    counts, called = step04.build(rated, stored, asked)
    assert called["items"].empty and called["global"].empty
    mine = counts[counts["model"] != "other models"]
    assert (mine["expected"] == mine["stored"]).all() and (mine["expected"] > 0).all()
    notes = rated[["person", "visit", "version"]].drop_duplicates()
    pcl = len(notes[notes["person"].isin(asked)])
    per_model = len(notes) * (9 + 7 + 8) + pcl * 20
    assert set(mine.loc[mine["table"] == "items", "expected"]) == {per_model}


def test_step04_stops_on_a_changed_prompt_a_wrong_value_or_a_missing_answer(rated_and_stored):
    rated, stored, asked = rated_and_stored
    rows = stored["items"]
    first_rated = rows["person"].isin(rated["person"]) & rows["answer"].notna()
    i = rows.index[first_rated][0]
    with pytest.raises(InputError, match="another prompt"):
        step04.build(rated, {**stored, "items": rows.assign(prompt_sha256=rows["prompt_sha256"].mask(rows.index == i,
                                                                                                    "0" * 64))}, asked)
    with pytest.raises(InputError, match="not an answer option"):
        step04.build(rated, {**stored, "items": rows.assign(value=rows["value"].mask(rows.index == i, 9.0))}, asked)
    with pytest.raises(InputError, match="no answer for 1 prompts"):
        step04.build(rated, {**stored, "items": rows.drop(i)}, asked)


def test_step04_calls_the_models_for_missing_answers(rated_and_stored, monkeypatch):
    rated, stored, asked = rated_and_stored
    rows, overall = stored["items"], stored["global"]
    item_row = rows[rows["person"].isin(rated["person"])].iloc[0]
    global_row = overall[overall["person"].isin(rated["person"])].iloc[0]
    replies = iter(["no idea", "Several days.", "about 7", "7"])
    seen = []
    monkeypatch.setattr(llm, "chat", lambda model, messages, effort, fmt=None: seen.append((model, effort))
                        or next(replies))
    counts, called = step04.build(rated, {"items": rows.drop(item_row.name), "global": overall.drop(global_row.name)},
                                  asked, call_model=True)
    new_item, new_global = called["items"].iloc[0], called["global"].iloc[0]
    assert (new_item["answer"], new_item["value"], new_global["value"]) == ("Several days", 1.0, 7.0)
    assert seen == [(item_row["model"], config.RATE_EFFORT)] * 2 + [(config.GLOBAL_MODEL, config.RATE_EFFORT)] * 2
    assert new_item["prompt_sha256"] == item_row["prompt_sha256"]
    assert counts["called"].sum() == 2


def test_step04_rates_pcl5_only_for_people_asked(rated_and_stored):
    rated, _, asked = rated_and_stored
    jobs, overall = step04.expected(rated, asked)
    assert set(jobs.loc[jobs["questionnaire"] == "pcl5", "person"]) <= asked
    assert set(overall.loc[overall["questionnaire"] == "pcl5", "person"]) <= asked
    assert set(overall["version"]) == {config.PRIMARY_VERSION}
    assert pd.Series(sorted(asked & set(rated["person"]))).isin(jobs["person"]).all()


def test_step04_leaves_out_calls_that_fail(rated_and_stored, monkeypatch):
    rated, stored, asked = rated_and_stored
    rows = stored["items"]
    gone = rows[rows["person"].isin(rated["person"])].index[:3]

    tries = []

    def fail(*args, **kwargs):
        tries.append(1)
        raise ConnectionError("no network")
    monkeypatch.setattr(config, "RETRY_WAIT", 0)
    monkeypatch.setattr(llm, "chat", fail)
    counts, called = step04.build(rated, {**stored, "items": rows.drop(gone)}, asked, call_model=True, workers=3)
    assert called["items"].empty and counts["called"].sum() == 0
    assert len(tries) == 3 * (config.CALL_RETRIES + 1)


def test_step04_retries_a_call_that_fails(rated_and_stored, monkeypatch):
    rated, stored, asked = rated_and_stored
    rows = stored["items"]
    gone = rows[rows["person"].isin(rated["person"])].index[:1]
    replies = iter([ConnectionError("rate limit"), "Several days"])

    def flaky(*args, **kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(config, "RETRY_WAIT", 0)
    monkeypatch.setattr(llm, "chat", flaky)
    counts, called = step04.build(rated, {**stored, "items": rows.drop(gone)}, asked, call_model=True)
    assert len(called["items"]) == 1 and counts["called"].sum() == 1


def test_step04_does_not_retry_an_error_that_cannot_pass(rated_and_stored, monkeypatch):
    rated, stored, asked = rated_and_stored
    rows = stored["items"]
    gone = rows[rows["person"].isin(rated["person"])].index[:2]
    tries = []

    def broken(*args, **kwargs):
        tries.append(1)
        raise PermissionError("wrong key")
    monkeypatch.setattr(config, "RETRY_WAIT", 60)
    monkeypatch.setattr(llm, "chat", broken)
    _, called = step04.build(rated, {**stored, "items": rows.drop(gone)}, asked, call_model=True)
    assert called["items"].empty and len(tries) == 2


class Refusal(Exception):
    def __init__(self, text, param=None):
        super().__init__(text)
        self.param = param


def test_unsupported_settings_only_when_the_error_says_so():
    names = ["temperature", "seed", "reasoning_effort"]
    assert llm.unsupported(Refusal("Error code: 400 - Unrecognized request argument supplied: reasoning_effort"),
                           names) == ["reasoning_effort"]
    assert llm.unsupported(Refusal("Error code: 400 - Unsupported value: 'temperature' does not support 0 with this "
                                   "model. Only the default (1) value is supported.", "temperature"),
                           names) == ["temperature"]
    assert llm.unsupported(Refusal("Error code: 400 - max_tokens is too large; received temperature=0, seed=0, "
                                   "reasoning_effort=medium", "max_tokens"), names) == []


def test_calls_at_once_all_drop_a_setting_the_model_refuses(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import openai
    sent, order = threading.Barrier(8), iter(range(8))

    def create(**kwargs):
        if "temperature" in kwargs:
            sent.wait(timeout=5)                                   # every call sends it before any refusal returns
            time.sleep(0.05 * next(order))                         # refusals come back one after another
            raise Refusal("Unsupported value: 'temperature' does not support 0 with this model.", "temperature")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))])
    monkeypatch.setattr(openai, "BadRequestError", Refusal)
    monkeypatch.setattr(llm, "_client", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(llm, "_refused", {})
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda _: llm.chat("m", [{"role": "user", "content": "x"}], "medium"), range(8)))
    assert replies == ["OK"] * 8 and llm._refused["m"] == {"temperature"}


def test_step04_saves_answers_as_they_come_and_resumes(rated_and_stored, synthetic_folder, tmp_path, monkeypatch):
    import shutil
    import sys
    rated, stored, asked = rated_and_stored
    inputs, steps = tmp_path / "inputs", tmp_path / "steps"
    shutil.copytree(synthetic_folder, inputs)
    steps.mkdir()
    rows = stored["items"]
    gone = rows[rows["person"].isin(rated["person"])].index[:2]
    rows.drop(gone).to_csv(inputs / "llm_items.csv", index=False)
    rated.to_csv(steps / "rated_notes.csv", index=False)
    pd.DataFrame({"person": sorted(set(rated["person"])),
                  "pcl5_asked_baseline": [float(p in asked) for p in sorted(set(rated["person"]))]}).to_csv(
        steps / "sample.csv", index=False)
    argv = ["04_score_notes.py", str(inputs), str(steps), str(steps), str(tmp_path / "out"), "--call-model"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: "Several days")
    step04.main()
    saved = pd.read_csv(tmp_path / "out" / "llm_items_called.csv", dtype={"person": str, "visit": str})
    assert len(saved) == 2

    def fail(*args, **kwargs):
        raise AssertionError("asked again")
    monkeypatch.setattr(llm, "chat", fail)
    step04.main()
    counts = pd.read_csv(tmp_path / "out" / "scoring.csv")
    mine = counts[counts["model"] != "other models"]
    assert (mine["stored"] == mine["expected"]).all() and mine["called"].sum() == 0
    assert len(pd.read_csv(tmp_path / "out" / "llm_items_called.csv")) == 2


def test_step04_complete_tables_hold_stored_and_new_answers(rated_and_stored, monkeypatch):
    rated, stored, asked = rated_and_stored
    rows = stored["items"]
    gone = rows[rows["person"].isin(rated["person"])].index[:2]
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: "Several days")
    _, called = step04.build(rated, {**stored, "items": rows.drop(gone)}, asked, call_model=True)
    full = step04.complete("items", rows.drop(gone), called["items"])
    key = schema.TABLES["llm_items"]["key"]
    assert list(full.columns) == list(schema.TABLES["llm_items"]["columns"])
    assert len(full) == len(rows) and not full.duplicated(key).any()
    new = full.merge(called["items"][[*key, "answer"]], on=key, suffixes=("", "_called"))
    assert len(new) == len(called["items"]) == len(gone)
    assert new["answer"].tolist() == new["answer_called"].tolist()


def test_ask_each_stops_on_an_error_in_the_code():
    def broken(job):
        raise KeyError("note")
    with pytest.raises(KeyError):
        llm.ask_each([{"a": 1}, {"a": 2}], broken, "test", ["a"])


def test_ask_each_counts_a_reply_that_is_not_json_as_a_failed_call():
    def garbled(job):
        raise json.JSONDecodeError("Expecting value", "<html>", 0)
    assert llm.ask_each([{"a": 1}, {"a": 2}], garbled, "test", ["a"]) == []


def test_ask_each_saves_answers_in_flight_before_stopping_on_a_bug(tmp_path):
    running = threading.Event()

    def answer(job):
        if job["a"] == 1:
            running.wait(5)   # fail only once the other call is under way
            raise KeyError("note")
        running.set()
        time.sleep(0.3)
        return job
    save = tmp_path / "called.csv"
    with pytest.raises(KeyError):
        llm.ask_each([{"a": 1}, {"a": 2}], answer, "test", ["a"], workers=2, save=save)
    assert pd.read_csv(save)["a"].tolist() == [2]
