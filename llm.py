# SPDX-License-Identifier: GPL-3.0-or-later
"""Language-model calls: OpenAI Chat Completions, temperature 0, seed 0. The endpoint and key come from the openai
package's own settings (OPENAI_BASE_URL, OPENAI_API_KEY)."""
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import config

_client = None
_refused: dict[str, set[str]] = {}  # settings a model rejected, left out of its later calls


def sha256(prompt: str) -> str:
    """SHA-256 of the exact prompt text, as stored beside each answer."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def chat(model: str, messages: list[dict], effort: str, response_format: dict | None = None) -> str:
    """One call; the reply text. A setting the model rejects (temperature, seed or reasoning effort) is dropped and
    the call repeated."""
    global _client
    from openai import BadRequestError, OpenAI
    if _client is None:
        _client = OpenAI(timeout=240, max_retries=3)
    settings = {"temperature": 0, "seed": 0, "reasoning_effort": effort}
    while True:
        kwargs = {k: v for k, v in settings.items() if k not in _refused.get(model, set())}
        if response_format:
            kwargs["response_format"] = response_format
        try:
            reply = _client.chat.completions.create(model=model, messages=messages, **kwargs)
            return reply.choices[0].message.content or ""
        except BadRequestError as error:
            bad = unsupported(error, [k for k in settings if k in kwargs])   # only settings this call sent
            if not bad:
                raise
            new = [k for k in bad if k not in _refused.get(model, set())]   # another call may have found them
            if new:
                print(f"{model}: left out {', '.join(new)} (not supported)", file=sys.stderr, flush=True)
            _refused.setdefault(model, set()).update(bad)


def unsupported(error: Exception, names: list[str]) -> list[str]:
    """The settings an error says the model does not support: its `param`, or a name after "Unrecognized request
    argument supplied", "Unsupported parameter" or "Unsupported value"."""
    text = str(error)
    said = re.compile(r"(?:unrecognized request argument supplied|unsupported (?:parameter|value))\W+([a-z_]+)",
                      re.IGNORECASE)
    named = {m.group(1).lower() for m in said.finditer(text)}
    if getattr(error, "param", None) in names and said.search(text):
        named.add(error.param)
    return [k for k in names if k in named]


def retryable(error: Exception) -> bool:
    """Whether a failed call may succeed later: a rate limit, timeout, lost connection or server error."""
    import openai
    return isinstance(error, (ConnectionError, TimeoutError, openai.RateLimitError, openai.APIConnectionError,
                              openai.InternalServerError))


def call_error(error: Exception) -> bool:
    """Whether an error came from the call (the API, the network, the system or a reply that is not JSON) rather
    than from this code."""
    import openai
    return isinstance(error, (openai.OpenAIError, OSError, json.JSONDecodeError))


def lab_messages(prompt: str) -> list[dict]:
    """An empty system message and the prompt as the user message, as in Wright et al. 2025."""
    return [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def parse_choice(text: str, options: list[str]) -> str | None:
    """The option a reply names: an exact match after lower-casing and dropping punctuation, otherwise the one option
    found as whole words (the longest of nested options); None if neither."""
    want = {_norm(o): o for o in options}
    reply = _norm(text)
    if reply in want:
        return want[reply]
    hits = [k for k in want if re.search(rf"\b{re.escape(k)}\b", reply)]
    hits = [h for h in hits if not any(h != o and h in o for o in hits)]
    return want[hits[0]] if len(hits) == 1 else None


def parse_number(text: str, lo: int, hi: int) -> int | None:
    """The whole number a reply consists of, if within [lo, hi]."""
    found = re.fullmatch(r"\s*(\d{1,3})(?:\.0+)?\s*\.?\s*", text)
    return int(found.group(1)) if found and lo <= int(found.group(1)) <= hi else None


def ask(model: str, prompt: str, parse, attempts: int, effort: str):
    """parse(reply) for the first reply it accepts, asking up to `attempts` times; None if none is accepted."""
    for _ in range(attempts):
        answer = parse(chat(model, lab_messages(prompt), effort))
        if answer is not None:
            return answer
    return None


def ask_each(jobs: list[dict], answer, name: str, columns: list[str], workers: int = 1, save: Path | None = None,
             blank=lambda row: False) -> list[dict]:
    """answer(job) for each job, `workers` at a time. A call that fails with an error that may pass is tried again
    config.CALL_RETRIES times after a wait that doubles from config.RETRY_WAIT seconds; one that still fails, or
    fails otherwise, is left out, so a later run asks again. An error from this code, not the call, stops the run.
    Each result is appended to `save` (a CSV with `columns`) as it arrives; progress is printed every 100 jobs,
    then the errors by type."""
    out, start, lock = [], time.time(), threading.Lock()
    retried, failed = Counter(), Counter()

    def one(job: dict) -> dict:
        for attempt in range(config.CALL_RETRIES + 1):
            try:
                return answer(dict(job))
            except Exception as error:
                if attempt == config.CALL_RETRIES or not retryable(error):
                    raise
                with lock:
                    retried[type(error).__name__] += 1
                time.sleep(config.RETRY_WAIT * 2 ** attempt)

    def report(final: bool = False) -> None:
        done, minutes = len(out) + sum(failed.values()), (time.time() - start) / 60
        left = (len(jobs) - done) * minutes / done if done else float("nan")
        print(f"{name}: {done}/{len(jobs)} asked, {sum(blank(r) for r in out)} without a valid answer, "
              f"{sum(failed.values())} failed calls, {sum(retried.values())} retries, {minutes:.1f} min"
              + ("" if final else f", about {left:.0f} min left"), flush=True)
        if final and (retried or failed):
            print(f"{name}: retried {dict(retried)}, failed {dict(failed)}", flush=True)

    if save is not None and not save.exists():
        pd.DataFrame(columns=columns).to_csv(save, index=False)
    bug = None
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for k, future in enumerate(as_completed(futures), 1):
            if future.cancelled():
                continue
            try:
                row = future.result()
            except Exception as error:
                if not call_error(error):   # a bug, not a failed call: start no more, keep what is running, then stop
                    if bug is None:
                        bug = error
                        for waiting in futures:
                            waiting.cancel()
                    continue
                failed[type(error).__name__] += 1
            else:
                out.append(row)
                if save is not None:
                    with lock:
                        pd.DataFrame([row], columns=columns).to_csv(save, mode="a", header=False, index=False)
            if k % 100 == 0:
                report()
    if jobs:
        report(final=True)
    if bug is not None:
        raise bug
    return out
