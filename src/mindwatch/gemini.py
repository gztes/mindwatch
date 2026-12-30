"""Gemini Developer API helper: JSON generation with retries for rate limits and bad output."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any

import httpx
import httpx2
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Current cheap/fast Flash-tier id from https://ai.google.dev/gemini-api/docs/models
DEFAULT_MODEL = "gemini-3.5-flash-lite"

MAX_ATTEMPTS = 6
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
REQUEST_TIMEOUT_MS = 600_000  # same 10-minute cap as the old Claude subprocess calls
# google-genai 3.12 talks HTTP through httpx2; those errors are not OSError/TimeoutError.
NETWORK_ERRORS = (OSError, TimeoutError, httpx.RequestError, httpx2.RequestError)


def require_api_key() -> str:
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "Set GEMINI_API_KEY in .env (create a key at https://aistudio.google.com/apikey)."
        )
    return key


def make_client() -> genai.Client:
    return genai.Client(
        api_key=require_api_key(),
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )


def parse_json_object(raw: str) -> dict | None:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _retry_after_seconds(exc: errors.APIError) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _backoff(attempt: int, retry_after: float | None = None) -> None:
    delay = retry_after if retry_after is not None else min(60.0, 2 ** attempt)
    time.sleep(delay + random.uniform(0, 0.5))


def generate_json(
    prompt: str,
    model: str,
    schema: dict[str, Any],
    client: genai.Client | None = None,
) -> dict | None:
    """Call Gemini and return a JSON object, retrying rate limits and malformed output."""
    client = client or make_client()
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=schema,
    )
    last_problem = "no response"
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
        except errors.APIError as exc:
            last_problem = f"{exc.code} {exc.message}"
            if exc.code not in RETRYABLE_STATUS or attempt == MAX_ATTEMPTS - 1:
                print(f"    gemini failed: {last_problem}", flush=True)
                return None
            print(f"    gemini {exc.code}, retrying ({attempt + 1}/{MAX_ATTEMPTS})", flush=True)
            _backoff(attempt, _retry_after_seconds(exc))
            continue
        except NETWORK_ERRORS as exc:
            last_problem = str(exc)
            if attempt == MAX_ATTEMPTS - 1:
                print(f"    gemini failed: {last_problem}", flush=True)
                return None
            print(f"    gemini network error, retrying ({attempt + 1}/{MAX_ATTEMPTS})", flush=True)
            _backoff(attempt)
            continue

        parsed = parse_json_object(response.text or "")
        if parsed is not None:
            return parsed
        last_problem = "malformed JSON"
        if attempt == MAX_ATTEMPTS - 1:
            break
        print(f"    gemini returned malformed JSON, retrying ({attempt + 1}/{MAX_ATTEMPTS})", flush=True)
        _backoff(attempt)

    print(f"    gemini failed: {last_problem}", flush=True)
    return None
