"""Reliable client for the chat-completion API (offline mock by default, real endpoint with LLM_MODE=live)."""
import os
import time
import warnings

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

# counters for the current run (see reset_stats)
stats = {"rate_limited_recovered": 0, "truncated": 0}


class LLMError(RuntimeError):
    """Raised for non-retryable HTTP errors (400, 401, 404) and when retries on 429 are exhausted."""


def reset_stats():
    """Zero the per-run counters (call together with mock_llm.reset() before each independent run)."""
    stats["rate_limited_recovered"] = 0
    stats["truncated"] = 0


def _transport():
    """Return (post_function, url, api_key). Live mode is chosen by the environment variable LLM_MODE=live."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests
        key = os.environ.get("OPENROUTER_API_KEY", "")           # the key is never written in code
        if not key:
            raise LLMError("LLM_MODE=live needs the OPENROUTER_API_KEY environment variable")
        return requests.post, os.environ.get("LLM_URL", LIVE_URL), key
    return mock_llm.post, mock_llm.URL, "offline-demo"


def call_llm_full(messages, temperature=0.0, max_tokens=300):
    """Call the API and return (text, finish_reason). Retries only on 429, at most 3 times, waiting BASE_DELAY * 2**n before retry n."""
    post, url, key = _transport()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    limited = 0
    for n in range(MAX_RETRIES + 1):
        resp = post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason")
            if finish == "length":
                stats["truncated"] += 1
                warnings.warn("reply was cut off (finish_reason='length'); raise max_tokens")
            stats["rate_limited_recovered"] += limited
            return choice["message"]["content"], finish
        if resp.status_code == 429:
            limited += 1
            if n < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** n)                  # retry number n waits BASE_DELAY * 2**n
                continue
            raise LLMError(f"rate limited (429) after {MAX_RETRIES} retries")
        if resp.status_code in (400, 401, 404):
            raise LLMError(f"HTTP {resp.status_code}: {resp.text}")   # no retry: the request itself is wrong
        raise LLMError(f"unexpected HTTP {resp.status_code}: {resp.text}")
    raise LLMError("unreachable")


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the API and return only the reply text (see call_llm_full for the finish reason)."""
    return call_llm_full(messages, temperature, max_tokens)[0]
