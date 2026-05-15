from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from agent_trading_lab.llm.deepseek import (
    DeepSeekClient,
    DeepSeekClientError,
    DeepSeekSettings,
)


def _settings(**overrides) -> DeepSeekSettings:
    base = dict(
        api_key="dummy",
        base_url="https://example.invalid",
        model="deepseek-v4-pro",
        timeout_seconds=1,
        max_retries=2,
        retry_backoff_seconds=0.0,
        retry_max_backoff_seconds=0.0,
    )
    base.update(overrides)
    return DeepSeekSettings(**base)


class _FakeResp:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self._body


def _openai_body(*, model: str = "deepseek-v4-pro", content_obj: dict | None = None, usage: dict | None = None) -> bytes:
    payload = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(content_obj or {"side": "hold", "confidence": 0.5}),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": usage
        or {
            "prompt_tokens": 120,
            "completion_tokens": 40,
            "total_tokens": 160,
            "completion_tokens_details": {"reasoning_tokens": 25},
        },
    }
    return json.dumps(payload).encode("utf-8")


def test_chat_json_ex_captures_full_meta():
    client = DeepSeekClient(_settings())

    def fake_urlopen(req, timeout=None):
        return _FakeResp(_openai_body(model="deepseek-v4-pro"))

    with patch("urllib.request.urlopen", fake_urlopen):
        parsed, meta = client.chat_json_ex([{"role": "user", "content": "hi"}])

    assert parsed == {"side": "hold", "confidence": 0.5}
    assert meta["request_model"] == "deepseek-v4-pro"
    assert meta["served_model"] == "deepseek-v4-pro"
    assert meta["model_mismatch"] is False
    assert meta["attempts"] == 1
    assert meta["errors"] == []
    assert meta["http_status"] == 200
    assert meta["usage"]["prompt_tokens"] == 120
    assert meta["usage"]["completion_tokens_details"]["reasoning_tokens"] == 25
    assert meta["latency_ms"] is not None and meta["latency_ms"] >= 0


def test_chat_json_ex_warns_on_model_mismatch(capsys):
    client = DeepSeekClient(_settings(model="deepseek-reasoner"))

    def fake_urlopen(req, timeout=None):
        return _FakeResp(_openai_body(model="deepseek-v4-flash"))

    with patch("urllib.request.urlopen", fake_urlopen):
        _parsed, meta = client.chat_json_ex([{"role": "user", "content": "hi"}])

    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert "deepseek-v4-flash" in captured.err
    assert "deepseek-reasoner" in captured.err
    assert meta["served_model"] == "deepseek-v4-flash"
    assert meta["request_model"] == "deepseek-reasoner"
    assert meta["model_mismatch"] is True


def test_chat_json_ex_retries_on_connection_reset_then_succeeds():
    client = DeepSeekClient(_settings())
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionResetError(104, "Connection reset by peer")
        return _FakeResp(_openai_body())

    with patch("urllib.request.urlopen", fake_urlopen):
        _parsed, meta = client.chat_json_ex([{"role": "user", "content": "hi"}])

    assert calls["n"] == 3
    assert meta["attempts"] == 3
    assert len(meta["errors"]) == 2
    assert meta["errors"][0]["type"] == "ConnectionResetError"
    assert meta["errors"][0]["attempt"] == 1


def test_chat_json_ex_raises_after_all_retries_exhausted():
    client = DeepSeekClient(_settings())

    def fake_urlopen(req, timeout=None):
        raise ConnectionResetError(104, "Connection reset by peer")

    with patch("urllib.request.urlopen", fake_urlopen):
        with pytest.raises(DeepSeekClientError) as ei:
            client.chat_json_ex([{"role": "user", "content": "hi"}])
    assert "Connection reset" in str(ei.value) or "104" in str(ei.value)


def test_chat_json_backward_compat_returns_parsed_only():
    client = DeepSeekClient(_settings())

    def fake_urlopen(req, timeout=None):
        return _FakeResp(_openai_body(content_obj={"side": "buy", "confidence": 0.9}))

    with patch("urllib.request.urlopen", fake_urlopen):
        parsed = client.chat_json([{"role": "user", "content": "hi"}])
    assert parsed == {"side": "buy", "confidence": 0.9}
