"""Offline unit tests for switchable GPT backends (no live API calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from benchmarks.robotwin.gpt.backend import (
    BACKEND_CODEX,
    BACKEND_RESPONSES,
    GPTAPIError,
    create_gpt_client,
    normalize_usage,
    resolve_backend,
)
from benchmarks.robotwin.gpt.codex_backend import CodexAppServerClient, EFFORT, MODEL
from benchmarks.robotwin.gpt.responses_backend import ResponsesAPIClient
from benchmarks.robotwin.gpt.responses_backend.client import (
    _extract_output_text,
    _responses_input,
)


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mode"],
    "properties": {"mode": {"type": "string"}},
}


def _skill_root(tmp_path: Path) -> Path:
    root = tmp_path / "skill"
    root.mkdir()
    (root / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    context = root / "context"
    context.mkdir()
    (context / "extra.md").write_text("extra context\n", encoding="utf-8")
    return root


def test_resolve_backend_defaults_to_chat_and_codex_when_auth_home_set(monkeypatch):
    monkeypatch.delenv("GPT_BACKEND", raising=False)
    monkeypatch.delenv("GPT_MODEL", raising=False)
    monkeypatch.delenv("GPT_CODEX_AUTH_HOME", raising=False)
    assert resolve_backend() == "chat"
    assert resolve_backend(None) == "chat"
    assert resolve_backend("Responses") == BACKEND_RESPONSES
    monkeypatch.setenv("GPT_CODEX_AUTH_HOME", "/tmp/codex-auth")
    assert resolve_backend() == BACKEND_CODEX
    assert resolve_backend("auto") == BACKEND_CODEX
    with pytest.raises(ValueError, match="Unsupported GPT backend"):
        resolve_backend("claude")


def test_resolve_backend_reads_env(monkeypatch):
    monkeypatch.setenv("GPT_BACKEND", "responses")
    assert resolve_backend() == BACKEND_RESPONSES
    assert resolve_backend("codex") == BACKEND_CODEX


@pytest.mark.parametrize("model", [
    "gpt-4o",
    "gpt-5.2",
    "gemini-2.5-pro",
])
def test_auto_backend_defaults_to_chat_and_preserves_overrides(monkeypatch, model):
    monkeypatch.delenv("GPT_BACKEND", raising=False)
    monkeypatch.delenv("GPT_CODEX_AUTH_HOME", raising=False)
    monkeypatch.setenv("GPT_MODEL", model)
    assert resolve_backend() == "chat"
    assert resolve_backend("auto", model=model) == "chat"
    assert resolve_backend("codex", model=model) == "codex"
    assert resolve_backend("chat", model=model) == "chat"
    assert resolve_backend("responses", model=model) == "responses"
    monkeypatch.setenv("GPT_BACKEND", "responses")
    assert resolve_backend(model=model) == "responses"
    assert resolve_backend("auto", model=model) == "chat"


@pytest.mark.parametrize("header", ["authorization", "api-key"])
def test_codex_preserves_selected_model_in_config_thread_and_record(tmp_path, monkeypatch, header):
    monkeypatch.delenv("GPT_CODEX_AUTH_HOME", raising=False)
    monkeypatch.setenv("GPT_API_AUTH_HEADER", header)
    monkeypatch.setattr(CodexAppServerClient, "_version", lambda self: "test")
    monkeypatch.setattr(CodexAppServerClient, "_launch", lambda self: None)
    client = create_gpt_client(
        "codex", model="gpt-5.2", api_key="test-key", base_url="https://example.test/v1",
        run_dir=tmp_path / "run", skill_root=_skill_root(tmp_path), codex_bin=sys.executable,
    )
    transport = MagicMock()
    transport.process.pid = 123
    transport.request.return_value = {"thread": {"id": "thread-test"}, "model": "gpt-5.2"}
    client.transport = transport
    try:
        config = (client.codex_home / "config.toml").read_text()
        assert 'model = "gpt-5.2"' in config
        if header == "api-key":
            assert '"api-key" = "test-key"' in config
            assert "experimental_bearer_token" not in config
        else:
            assert 'experimental_bearer_token = "test-key"' in config
            assert '"api-key"' not in config
        client.start_episode(0, "blocks_ranking_rgb", "arrange the blocks")
        call = next(c for c in transport.request.call_args_list if c.args[0] == "thread/start")
        assert call.args[1]["model"] == "gpt-5.2"
        assert call.args[1]["allowProviderModelFallback"] is False
        record = json.loads((client.workspace / "worker.json").read_text())
        assert record["model"] == "gpt-5.2"
        assert record["backend"] == "codex"
    finally:
        client.close()


@pytest.mark.parametrize("header,value,absent", [
    ("authorization", "Bearer test-key", "api-key"),
    ("api-key", "test-key", "authorization"),
])
def test_chat_auth_header_supports_azure_without_mixing_credentials(
    tmp_path, monkeypatch, header, value, absent,
):
    monkeypatch.setenv("GPT_API_AUTH_HEADER", header)
    client = create_gpt_client(
        "chat", api_key="test-key", base_url="https://example.test/v1",
        run_dir=tmp_path / "run", skill_root=_skill_root(tmp_path), model="gpt-5.2",
    )
    try:
        assert client._http.headers[header] == value
        assert absent not in client._http.headers
        assert client.model == "gpt-5.2"
    finally:
        client.close()


def test_normalize_usage_maps_cache_and_aliases():
    usage = normalize_usage(
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 40},
            "output_tokens_details": {"reasoning_tokens": 8},
            "total_tokens": 120,
        }
    )
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cached_input_tokens": 40,
        "reasoning_tokens": 8,
        "total_tokens": 120,
    }
    camel = normalize_usage(
        {
            "inputTokens": 10,
            "cachedInputTokens": 3,
            "outputTokens": 2,
            "reasoningOutputTokens": 1,
        }
    )
    assert camel["prompt_tokens"] == 10
    assert camel["cached_input_tokens"] == 3
    assert camel["total_tokens"] == 12
    chat = normalize_usage(
        {
            "prompt_tokens": 7000,
            "completion_tokens": 300,
            "total_tokens": 7300,
            "prompt_tokens_details": {"cached_tokens": 2048},
            "completion_tokens_details": {"reasoning_tokens": 120},
        }
    )
    assert chat == {
        "prompt_tokens": 7000,
        "completion_tokens": 300,
        "cached_input_tokens": 2048,
        "reasoning_tokens": 120,
        "total_tokens": 7300,
    }


@pytest.mark.parametrize("mode", ["trace", "off"])
def test_responses_client_sticky_routing_headers(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("GPT_STICKY_ROUTING", mode)
    client = ResponsesAPIClient(
        api_key="k", base_url="https://example.test/v1",
        run_dir=tmp_path / "logs", skill_root=_skill_root(tmp_path),
    )
    try:
        first, second = client._routing_headers(), client._routing_headers()
        if mode == "off":
            assert first == {}
            return
        version, trace_id, span_id, flags = first["traceparent"].split("-")
        assert (version, flags, len(trace_id), len(span_id)) == ("00", "01", 32, 16)
        assert second["traceparent"].split("-")[1] == trace_id
        assert second["traceparent"].split("-")[2] != span_id
        client.recover()
        assert client._routing_headers()["traceparent"].split("-")[1] != trace_id
    finally:
        client.close()


def test_responses_client_rejects_unknown_sticky_routing(tmp_path, monkeypatch):
    monkeypatch.setenv("GPT_STICKY_ROUTING", "sticky")
    with pytest.raises(ValueError, match="GPT_STICKY_ROUTING"):
        ResponsesAPIClient(
            api_key="k", base_url="https://example.test/v1",
            run_dir=tmp_path / "logs", skill_root=_skill_root(tmp_path),
        )


def test_create_gpt_client_selects_backend(tmp_path, monkeypatch):
    monkeypatch.delenv("GPT_BACKEND", raising=False)
    skill = _skill_root(tmp_path)
    monkeypatch.setattr(
        "benchmarks.robotwin.gpt.codex_backend.client.CodexAppServerClient.__init__",
        lambda self, **kwargs: setattr(self, "kwargs", kwargs),
    )
    codex = create_gpt_client(
        "codex",
        api_key="k",
        base_url="https://example.test/v1",
        run_dir=tmp_path / "run",
        skill_root=skill,
        live_image_window=3,
        visual_replay_images=2,
    )
    assert isinstance(codex, CodexAppServerClient)
    assert codex.kwargs["live_image_window"] == 3
    assert codex.kwargs["visual_replay_images"] == 2

    responses = create_gpt_client(
        "responses",
        api_key="k",
        base_url="https://example.test/v1/",
        run_dir=tmp_path / "run2",
        skill_root=skill,
    )
    assert isinstance(responses, ResponsesAPIClient)
    assert responses.url == "https://example.test/v1/responses"
    assert responses.model == MODEL
    assert responses.reasoning_effort == EFFORT
    responses.close()


def test_responses_input_converts_images_and_compact_history():
    content = [
        {"type": "text", "text": "state"},
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64,abc",
                "detail": "high",
            },
        },
    ]
    history = {"recent_guidance": [{"decision": 0, "mode": "guide"}]}
    payload = _responses_input(content, history=history)
    assert payload[0]["role"] == "user"
    parts = payload[0]["content"]
    assert parts[0]["type"] == "input_text"
    assert "COMPACT EPISODE MEMORY" in parts[0]["text"]
    assert '"decision":0' in parts[0]["text"]
    assert parts[1] == {"type": "input_text", "text": "state"}
    assert parts[2] == {
        "type": "input_image",
        "image_url": "data:image/jpeg;base64,abc",
        "detail": "high",
    }


def test_extract_output_text_prefers_message_json():
    body = {
        "output": [
            {"type": "reasoning", "content": [{"type": "output_text", "text": "think"}]},
            {
                "type": "message",
                "content": [{"type": "output_text", "text": '{"mode":"guide"}'}],
            },
        ]
    }
    assert _extract_output_text(body) == '{"mode":"guide"}'
    assert _extract_output_text({"output_text": "  top  "}) == "top"
    assert (
        _extract_output_text(
            {"choices": [{"message": {"content": '{"mode":"complete"}'}}]}
        )
        == '{"mode":"complete"}'
    )


def test_chat_client_image_schema_model_and_rate_limit(tmp_path):
    from benchmarks.robotwin.gpt.chat_backend import ChatCompletionsClient

    client = create_gpt_client(
        "chat", api_key="test-key", base_url="https://example.test/v1",
        run_dir=tmp_path / "chat", skill_root=_skill_root(tmp_path),
        model="gemini-2.5-pro",
    )
    assert isinstance(client, ChatCompletionsClient)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={
        "model": "gemini-2.5-pro", "choices": [{"message": {"content": '{"mode":"guide"}'}}],
    }))
    client._http.close()
    client._http = httpx.Client(transport=transport)
    client.start_episode(0, "stack_bowls", "stack the bowls")
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YQ=="}}]
    payload = client._request_payload(content, SCHEMA, {"previous": "guide"})
    assert payload["model"] == "gemini-2.5-pro"
    assert payload["messages"][1]["content"][-1] == content[0]
    assert "COMPACT EPISODE MEMORY" in payload["messages"][1]["content"][0]["text"]
    assert payload["response_format"]["json_schema"]["schema"] == SCHEMA
    assert "reasoning" not in payload
    assert client.url.endswith("/chat/completions")
    assert client.decide(content, SCHEMA)["choices"][0]["message"]["content"] == '{"mode":"guide"}'
    client._http.close()
    client._http = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(429, json={"error": "limited"})))
    with pytest.raises(GPTAPIError) as exc:
        client.decide(content, SCHEMA)
    assert exc.value.status_code == 429 and exc.value.retryable
    client.close()


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload
        self.text = (
            payload if isinstance(payload, str) else json.dumps(payload)
        )

    def json(self):
        if isinstance(self._payload, str):
            return json.loads(self._payload)
        return self._payload


def test_responses_client_builds_strict_schema_request_and_parses_usage(tmp_path):
    skill = _skill_root(tmp_path)
    client = ResponsesAPIClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        run_dir=tmp_path / "logs",
        skill_root=skill,
        timeout_s=12.0,
    )
    posted: dict[str, Any] = {}

    def fake_post(url, json=None, headers=None):  # noqa: A002 - mirror httpx signature
        posted["url"] = url
        posted["json"] = json
        posted["headers"] = headers
        return _FakeResponse(
            200,
            {
                "id": "resp_1",
                "model": MODEL,
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": '{"mode":"guide"}'}
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 12},
                    "total_tokens": 60,
                },
            },
        )

    client._http = MagicMock()
    client._http.post.side_effect = fake_post
    client.start_episode(0, "adjust_bottle", "adjust the bottle", task_recipe="# recipe")
    assert "extra context" in client.instructions
    assert "# recipe" in client.instructions
    assert "Working directory:" not in client.instructions
    worker = json.loads(
        (tmp_path / "logs/episode_0000/responses_workspace/worker.json").read_text()
    )
    assert worker["backend"] == "responses"
    assert worker["model"] == MODEL

    result = client.decide(
        [
            {"type": "text", "text": "observe"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,qq==", "detail": "high"},
            },
        ],
        SCHEMA,
        history={"recent_guidance": [{"decision": 0}]},
    )
    assert posted["url"] == "https://example.test/v1/responses"
    body = posted["json"]
    assert body["model"] == MODEL
    assert body["store"] is False
    assert body["reasoning"] == {"effort": EFFORT}
    assert body["text"]["format"] == {
        "type": "json_schema",
        "name": "robotwin_guidance",
        "strict": True,
        "schema": SCHEMA,
    }
    assert body["instructions"] == client.instructions
    assert "tools" not in body
    assert body["input"][0]["content"][0]["type"] == "input_text"
    assert "COMPACT EPISODE MEMORY" in body["input"][0]["content"][0]["text"]
    assert body["input"][0]["content"][-1]["type"] == "input_image"
    assert result["choices"][0]["message"]["content"] == '{"mode":"guide"}'
    assert result["model_calls"] == 1
    assert result["usage"]["prompt_tokens"] == 50
    assert result["usage"]["cached_input_tokens"] == 12
    assert result["usage"]["completion_tokens"] == 10
    client.close()


def test_responses_client_marks_http_errors_retryable(tmp_path):
    skill = _skill_root(tmp_path)
    client = ResponsesAPIClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        run_dir=tmp_path / "logs",
        skill_root=skill,
    )
    client.start_episode(1, "task", "do it")
    client._http = MagicMock()
    client._http.post.return_value = _FakeResponse(429, {"error": "rate limit"})
    with pytest.raises(GPTAPIError, match="HTTP 429") as exc_info:
        client.decide([{"type": "text", "text": "x"}], SCHEMA, history=None)
    assert exc_info.value.retryable is True

    client._http.post.side_effect = httpx.TimeoutException("timed out")
    with pytest.raises(GPTAPIError, match="timeout") as exc_info:
        client.decide([{"type": "text", "text": "x"}], SCHEMA, history=None)
    assert exc_info.value.retryable is True

    client._http.post.side_effect = httpx.ProxyError("403 Forbidden")
    with pytest.raises(GPTAPIError, match="transport error: 403") as exc_info:
        client.decide([{"type": "text", "text": "x"}], SCHEMA, history=None)
    assert exc_info.value.retryable is True
    client.close()


def test_responses_client_saves_observation_jpeg(tmp_path):
    skill = _skill_root(tmp_path)
    client = ResponsesAPIClient(
        api_key="k",
        base_url="https://example.test/v1",
        run_dir=tmp_path / "logs",
        skill_root=skill,
    )
    client.start_episode(2, "task", "do it")
    import base64

    payload = base64.b64encode(b"jpeg-bytes").decode()
    path = client.save_observation_image(
        3, "head_camera", f"data:image/jpeg;base64,{payload}"
    )
    assert path is not None
    assert Path(path).read_bytes() == b"jpeg-bytes"
    client.close()
