"""Stateless direct Responses API client without Codex tool/workspace overhead."""

from __future__ import annotations

import atexit
import base64
import json
import os
import secrets
from pathlib import Path
from typing import Any, Mapping

import httpx

from ..backend import (
    GPTAPIError,
    build_developer_instructions,
    is_retryable,
    normalize_usage,
)
from ..codex_backend.config import EFFORT, MODEL


class ResponsesAPIClient:
    """One HTTP client; each decide() call is a self-contained Responses request."""

    backend = "responses"
    endpoint = "responses"
    api_name = "Responses"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        run_dir: Path,
        skill_root: Path,
        timeout_s: float = 900.0,
        model: str = MODEL,
        reasoning_effort: str = EFFORT,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
        if not base_url:
            raise ValueError("OPENAI_BASE_URL is required")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.url = f"{self.base_url}/{self.endpoint}"
        self.run_dir = run_dir.resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.skill_root = skill_root.resolve()
        self.timeout_s = float(timeout_s)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.instructions = ""
        self._episode_context: tuple[int, str, str, str] | None = None
        self.workspace: Path | None = None
        self.last_context_refresh: dict[str, Any] | None = None
        auth_header = os.environ.get("GPT_API_AUTH_HEADER", "authorization").strip().lower()
        if auth_header not in {"authorization", "api-key"}:
            raise ValueError("GPT_API_AUTH_HEADER must be authorization or api-key")
        auth_value = self.api_key if auth_header == "api-key" else f"Bearer {self.api_key}"
        # Optional W3C traceparent header for gateways that support sticky
        # prompt-cache routing (trace | off; default off).
        self.sticky_routing = os.environ.get("GPT_STICKY_ROUTING", "off").strip().lower()
        if self.sticky_routing not in {"trace", "off"}:
            raise ValueError("GPT_STICKY_ROUTING must be trace or off")
        self._trace_id = secrets.token_hex(16)
        self._http = httpx.Client(
            timeout=httpx.Timeout(self.timeout_s, connect=30.0),
            headers={
                auth_header: auth_value,
                "Content-Type": "application/json",
            },
        )
        atexit.register(self.close)

    def start_episode(
        self,
        episode: int,
        task: str,
        instruction: str,
        task_recipe: str | None = None,
    ) -> None:
        recipe = str(task_recipe or "").strip()
        context = (int(episode), str(task), str(instruction), recipe)
        if self._episode_context == context and self.instructions:
            return
        workspace = self.run_dir / f"episode_{episode:04d}" / f"{self.backend}_workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        if recipe:
            (workspace / "TASK_RECIPE.md").write_text(recipe + "\n", encoding="utf-8")
        self.instructions = build_developer_instructions(
            self.skill_root,
            task=task,
            instruction=instruction,
            task_recipe=recipe,
            workspace=None,
        )
        self.workspace = workspace
        self._episode_context = context
        self.last_context_refresh = None
        (workspace / "worker.json").write_text(
            json.dumps(
                {
                    "backend": self.backend,
                    "model": self.model,
                    "reasoning_effort": self.reasoning_effort,
                    f"{self.backend}_endpoint": self.url,
                    "sticky_routing": self.sticky_routing,
                    "developer_instructions_chars": len(self.instructions),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _request_payload(
        self,
        content: list[dict[str, Any]],
        output_schema: dict[str, Any],
        history: Mapping[str, Any] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "instructions": self.instructions,
            "input": _responses_input(content, history=history),
            "store": False,
            "reasoning": {"effort": self.reasoning_effort},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "robotwin_guidance",
                    "strict": True,
                    "schema": output_schema,
                }
            },
        }

    def decide(
        self,
        content: list[dict[str, Any]],
        output_schema: dict[str, Any],
        history: Mapping[str, Any] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not self.instructions:
            raise RuntimeError(f"{self.backend} episode has not been started")
        payload = self._request_payload(content, output_schema, history)
        try:
            response = self._http.post(self.url, json=payload, headers=self._routing_headers())
        except httpx.TimeoutException as exc:
            message = f"{self.api_name} API timeout: {exc}"
            raise GPTAPIError(message, retryable=True) from exc
        except httpx.TransportError as exc:
            # Includes proxy CONNECT rejections ("403 Forbidden"), which the HTTP proxy returns intermittently.
            message = f"{self.api_name} API transport error: {exc}"
            raise GPTAPIError(message, retryable=True) from exc
        except httpx.HTTPError as exc:
            message = f"{self.api_name} API transport error: {exc}"
            raise GPTAPIError(message, retryable=is_retryable(message)) from exc

        body_text = response.text
        if response.status_code >= 400:
            message = (
                f"{self.api_name} API HTTP {response.status_code}: "
                f"{body_text[:800]}"
            )
            raise GPTAPIError(message, retryable=is_retryable(message))
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise GPTAPIError(
                f"{self.api_name} API returned non-JSON body: {body_text[:400]}",
                retryable=False,
            ) from exc
        if not isinstance(body, Mapping):
            raise GPTAPIError(f"{self.api_name} API returned a non-object payload", retryable=False)
        answer = _extract_output_text(body)
        if not answer:
            raise GPTAPIError(
                f"{self.api_name} API completed without a final JSON answer",
                retryable=False,
            )
        usage = normalize_usage(body.get("usage", {}) if isinstance(body.get("usage"), Mapping) else {})
        return {
            "id": str(body.get("id") or ""),
            "model": str(body.get("model") or self.model),
            "usage": usage,
            "model_calls": 1,
            "choices": [{"message": {"content": answer}}],
        }

    def save_observation_image(
        self, decision: int, camera_name: str, data_url: str
    ) -> str | None:
        if self.workspace is None:
            return None
        prefix = "data:image/jpeg;base64,"
        if not data_url.startswith(prefix):
            raise ValueError("Expected a JPEG data URL")
        directory = self.workspace / "observations" / f"decision_{decision:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{camera_name}.jpg"
        path.write_bytes(base64.b64decode(data_url[len(prefix) :], validate=True))
        return str(path)

    def _routing_headers(self) -> dict[str, str]:
        if self.sticky_routing == "off":
            return {}
        return {"traceparent": f"00-{self._trace_id}-{secrets.token_hex(8)}-01"}

    def recover(self) -> None:
        # A failed call may come from an overloaded provider; re-pin elsewhere.
        self._trace_id = secrets.token_hex(16)

    def reset_episode(self) -> None:
        self.instructions = ""
        self.workspace = None
        self._episode_context = None
        self.last_context_refresh = None

    def close(self) -> None:
        self.reset_episode()
        if getattr(self, "_http", None) is not None:
            self._http.close()
            self._http = None


def _responses_input(
    content: list[dict[str, Any]],
    *,
    history: Mapping[str, Any] | list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if history:
        parts.append(
            {
                "type": "input_text",
                "text": (
                    "COMPACT EPISODE MEMORY. Recent guidance and execution "
                    "feedback only; not pending commands:\n"
                    + json.dumps(history, ensure_ascii=False, separators=(",", ":"))
                ),
            }
        )
    for item in content:
        kind = item.get("type")
        if kind == "text":
            parts.append({"type": "input_text", "text": str(item.get("text", ""))})
        elif kind == "image_url":
            image = item.get("image_url", {})
            if not isinstance(image, Mapping) or not image.get("url"):
                raise ValueError("Responses image input is missing image_url.url")
            part: dict[str, Any] = {
                "type": "input_image",
                "image_url": str(image["url"]),
            }
            detail = image.get("detail")
            if detail is not None:
                part["detail"] = detail
            parts.append(part)
        else:
            raise ValueError(f"Unsupported Responses input type: {kind}")
    return [{"role": "user", "content": parts}]


def _extract_output_text(body: Mapping[str, Any]) -> str:
    # Preferred: top-level convenience field on some Responses deployments.
    for key in ("output_text", "text"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    output = body.get("output")
    if isinstance(output, list):
        chunks: list[str] = []
        for item in output:
            if not isinstance(item, Mapping):
                continue
            if item.get("type") not in {None, "message", "output_text"}:
                # Skip reasoning/tool items; only collect final assistant text.
                if item.get("type") != "message":
                    continue
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                chunks.append(content.strip())
                continue
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                if part.get("type") in {"output_text", "text"}:
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        chunks.append(text.strip())
                elif isinstance(part.get("text"), str) and part["text"].strip():
                    chunks.append(str(part["text"]).strip())
        if chunks:
            return chunks[-1]

    # Chat Completions-shaped fallbacks for proxy gateways.
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        if isinstance(message, Mapping):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""
