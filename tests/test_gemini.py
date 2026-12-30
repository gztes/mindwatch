import json

import httpx2
import pytest
from google.genai.errors import ClientError

from mindwatch.classify import SCHEMA, classify_batch_gemini
from mindwatch.gemini import (
    DEFAULT_MODEL,
    REQUEST_TIMEOUT_MS,
    generate_json,
    make_client,
    parse_json_object,
    require_api_key,
)
from mindwatch.watch import EXTRACT_SCHEMA, extract


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, outcomes):
        self.models = FakeModels(outcomes)


def test_parse_json_object_tolerates_fences():
    assert parse_json_object('```json\n{"ok": true}\n```') == {"ok": True}
    assert parse_json_object("not json") is None


def test_require_api_key_reads_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert require_api_key() == "test-key"


def test_require_api_key_exits_when_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("mindwatch.gemini.load_dotenv", lambda: None)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        require_api_key()


def test_generate_json_returns_object_and_sends_schema(monkeypatch):
    monkeypatch.setattr("mindwatch.gemini.time.sleep", lambda *_: None)
    client = FakeClient([FakeResponse('{"labels": []}')])
    out = generate_json("prompt", DEFAULT_MODEL, SCHEMA, client=client)
    assert out == {"labels": []}
    call = client.models.calls[0]
    assert call["model"] == DEFAULT_MODEL
    assert call["contents"] == "prompt"
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_json_schema == SCHEMA


def test_generate_json_retries_malformed_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr("mindwatch.gemini.time.sleep", lambda s: sleeps.append(s))
    client = FakeClient([FakeResponse("nope"), FakeResponse('{"tldr": "ok"}')])
    assert generate_json("prompt", DEFAULT_MODEL, EXTRACT_SCHEMA, client=client) == {"tldr": "ok"}
    assert len(client.models.calls) == 2
    assert sleeps


def test_generate_json_retries_rate_limit(monkeypatch):
    monkeypatch.setattr("mindwatch.gemini.time.sleep", lambda *_: None)
    err = ClientError(429, {"error": {"message": "RESOURCE_EXHAUSTED", "status": "RESOURCE_EXHAUSTED"}})
    client = FakeClient([err, FakeResponse('{"ok": true}')])
    assert generate_json("prompt", DEFAULT_MODEL, {"type": "object"}, client=client) == {"ok": True}
    assert len(client.models.calls) == 2


def test_generate_json_retries_httpx2_timeout(monkeypatch):
    monkeypatch.setattr("mindwatch.gemini.time.sleep", lambda *_: None)
    client = FakeClient([httpx2.TimeoutException("stalled"), FakeResponse('{"ok": true}')])
    assert generate_json("prompt", DEFAULT_MODEL, {"type": "object"}, client=client) == {"ok": True}
    assert len(client.models.calls) == 2


def test_generate_json_retries_httpx2_connect_error(monkeypatch):
    monkeypatch.setattr("mindwatch.gemini.time.sleep", lambda *_: None)
    client = FakeClient([httpx2.ConnectError("refused"), FakeResponse('{"ok": true}')])
    assert generate_json("prompt", DEFAULT_MODEL, {"type": "object"}, client=client) == {"ok": True}
    assert len(client.models.calls) == 2


def test_make_client_sets_request_timeout(monkeypatch):
    captured = {}

    class Dummy:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("mindwatch.gemini.genai.Client", Dummy)
    make_client()
    assert captured["api_key"] == "test-key"
    assert captured["http_options"].timeout == REQUEST_TIMEOUT_MS


def test_generate_json_gives_up_on_non_retryable_error(monkeypatch):
    monkeypatch.setattr("mindwatch.gemini.time.sleep", lambda *_: None)
    err = ClientError(400, {"error": {"message": "bad request", "status": "INVALID_ARGUMENT"}})
    client = FakeClient([err])
    assert generate_json("prompt", DEFAULT_MODEL, {"type": "object"}, client=client) is None
    assert len(client.models.calls) == 1


def test_classify_batch_gemini_maps_labels():
    items = [{"id": "x1"}, {"id": "x2"}]
    payload = {
        "labels": [
            {"i": 0, "cat": "ml", "score": 8, "why": "core ML"},
            {"i": 1, "cat": "other", "score": 1, "why": "noise"},
        ]
    }
    client = FakeClient([FakeResponse(json.dumps(payload))])
    out = classify_batch_gemini(items, DEFAULT_MODEL, client=client)
    assert out == [
        {"id": "x1", "cat": "ml", "score": 8, "why": "core ML"},
        {"id": "x2", "cat": "other", "score": 1, "why": "noise"},
    ]


def test_cli_classify_gemini_writes_labels(tmp_path, monkeypatch):
    import sys

    from mindwatch.cli import main

    data = tmp_path / "data"
    data.mkdir()
    saves = [
        {"id": "x1", "title": "Karpathy micrograd", "summary": "autograd", "type": "YouTubeVideo"},
        {"id": "x2", "title": "nightlife", "summary": "club", "type": "InstagramReel"},
    ]
    (data / "saves.jsonl").write_text("".join(json.dumps(s) + "\n" for s in saves), encoding="utf-8")
    payload = {
        "labels": [
            {"i": 0, "cat": "ml", "score": 9, "why": "core ML"},
            {"i": 1, "cat": "other", "score": 1, "why": "noise"},
        ]
    }
    client = FakeClient([FakeResponse(json.dumps(payload))])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("mindwatch.classify.make_client", lambda: client)
    monkeypatch.setattr(sys, "argv", ["mindwatch", "classify", "--backend", "gemini", "--batch", "50", "--workers", "4"])
    main()
    labels = {json.loads(line)["id"]: json.loads(line) for line in (data / "labels.jsonl").read_text(encoding="utf-8").splitlines()}
    assert labels["x1"] == {"id": "x1", "cat": "ml", "score": 9, "why": "core ML"}
    assert labels["x2"] == {"id": "x2", "cat": "other", "score": 1, "why": "noise"}


def test_cli_watch_extracts_with_gemini(tmp_path, monkeypatch):
    import sys

    from mindwatch.cli import main

    data = tmp_path / "data"
    data.mkdir()
    save = {
        "id": "vid1",
        "title": "micrograd",
        "summary": "autograd",
        "url": "https://youtu.be/x",
        "type": "YouTubeVideo",
        "created": "2026-05-01",
    }
    (data / "saves.jsonl").write_text(json.dumps(save) + "\n", encoding="utf-8")
    (data / "labels.jsonl").write_text(
        json.dumps({"id": "vid1", "cat": "ml", "score": 9, "why": "core"}) + "\n", encoding="utf-8"
    )
    audio = data / "media" / "vid1.mp3"
    audio.parent.mkdir()
    audio.write_bytes(b"fake")
    payload = {
        "tldr": "Build autograd.",
        "tools": ["PyTorch"],
        "repos": ["karpathy/micrograd"],
        "steps": ["write Value class"],
        "claims": [],
        "verdict": "build it",
    }
    client = FakeClient([FakeResponse(json.dumps(payload))])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("mindwatch.watch.download_audio", lambda *a, **k: audio)
    monkeypatch.setattr("mindwatch.watch.transcribe", lambda *a, **k: "word " * 60)
    monkeypatch.setattr("mindwatch.gemini.make_client", lambda: client)
    monkeypatch.setattr(sys, "argv", ["mindwatch", "watch", "-n", "1", "--min-score", "7"])
    main()
    note = (data / "watched" / "vid1.md").read_text(encoding="utf-8")
    assert "Build autograd." in note and "karpathy/micrograd" in note and "build it" in note


def test_extract_returns_watch_fields():
    payload = {
        "tldr": "Build autograd.",
        "tools": ["PyTorch"],
        "repos": ["karpathy/micrograd"],
        "steps": ["write Value class"],
        "claims": [],
        "verdict": "build it",
    }
    client = FakeClient([FakeResponse(json.dumps(payload))])
    item = {"title": "micrograd", "summary": "autograd"}
    out = extract(item, "today we build backprop " * 20, model=DEFAULT_MODEL, client=client)
    assert out == payload
    assert "micrograd" in client.models.calls[0]["contents"]
    assert client.models.calls[0]["config"].response_json_schema == EXTRACT_SCHEMA
