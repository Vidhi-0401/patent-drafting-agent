"""Thin LLM wrapper over an OpenAI-compatible endpoint (Gemini by default).

Config comes from the environment (.env): LLM_API_KEY, LLM_BASE_URL, LLM_MODEL.
Features: Postgres response cache, retry with exponential backoff on 429/503/5xx,
and a minimum interval between requests to stay inside free-tier rate limits.
"""

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from sqlalchemy import text
from sqlalchemy.engine import Engine

RETRY_STATUSES = {429, 500, 502, 503, 504}


@dataclass
class LLMResult:
    text: str
    model: str
    tokens_in: int | None
    tokens_out: int | None
    cached: bool
    latency_s: float | None = None  # wall time of the original call, including retries and throttling
    attempts: int = 1


def cache_key(model: str, system: str, user: str, params: dict) -> str:
    blob = json.dumps([model, system, user, params], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class LLM:
    def __init__(
        self, engine: Engine | None = None, *, min_interval: float | None = None, max_retries: int = 8, model: str | None = None
    ):
        load_dotenv()
        self.engine = engine
        self.model = model or os.environ["LLM_MODEL"]  # `model` lets e.g. the judge use a different model
        self.client = OpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ.get("LLM_BASE_URL"),
            max_retries=0,  # we do our own retries so we can log and back off
            timeout=120,
        )
        # ~15 requests/minute by default; override with LLM_MIN_INTERVAL seconds
        self.min_interval = min_interval if min_interval is not None else float(os.environ.get("LLM_MIN_INTERVAL", "4"))
        self.max_retries = max_retries
        self._last_call = 0.0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def complete(
        self, system: str, user: str, *, max_tokens: int = 4096, temperature: float = 0.7, salt: str = "", json_mode: bool = False
    ) -> LLMResult:
        """`salt` lets a caller bypass the cache deliberately (e.g. a retry for a bad output)."""
        params = {"max_tokens": max_tokens, "temperature": temperature, "salt": salt}
        if json_mode:
            params["json_mode"] = True  # only added when on, so existing cache keys are unchanged
        key = cache_key(self.model, system, user, params)
        if self.engine is not None:
            with self.engine.connect() as c:
                row = c.execute(
                    text("SELECT response, tokens_in, tokens_out, latency_s FROM llm_cache WHERE key = :k"), {"k": key}
                ).first()
            if row:
                return LLMResult(row[0], self.model, row[1], row[2], True, float(row[3]) if row[3] is not None else None)

        last_err: Exception | None = None
        t0 = time.monotonic()
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **({"response_format": {"type": "json_object"}} if json_mode else {}),
                )
                out = (resp.choices[0].message.content or "").strip()
                if not out:
                    raise ValueError("empty completion")
                usage = resp.usage
                result = LLMResult(
                    out,
                    self.model,
                    getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                    False,
                    time.monotonic() - t0,
                    attempt + 1,
                )
                if self.engine is not None:
                    with self.engine.begin() as c:
                        c.execute(
                            text(
                                "INSERT INTO llm_cache (key, model, response, tokens_in, tokens_out, latency_s) "
                                "VALUES (:k, :m, :r, :ti, :to, :lat) ON CONFLICT (key) DO NOTHING"
                            ),
                            dict(k=key, m=self.model, r=out, ti=result.tokens_in, to=result.tokens_out, lat=result.latency_s),
                        )
                return result
            except APIStatusError as e:
                if e.status_code not in RETRY_STATUSES:
                    raise
                last_err = e
            except (APIConnectionError, APITimeoutError, ValueError) as e:
                last_err = e
            delay = min(60.0, 2.0 * 2**attempt) + random.uniform(0, 1)
            print(f"  [llm] {type(last_err).__name__} (attempt {attempt + 1}/{self.max_retries}); retrying in {delay:.0f}s")
            time.sleep(delay)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")
