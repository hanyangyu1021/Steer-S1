"""Shared GPT backend contract for Codex and direct Responses clients."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Protocol

BACKEND_CODEX = "codex"
BACKEND_RESPONSES = "responses"
BACKEND_CHAT = "chat"
BACKEND_AUTO = "auto"
SUPPORTED_BACKENDS = frozenset({BACKEND_AUTO, BACKEND_CODEX, BACKEND_RESPONSES, BACKEND_CHAT})


class GPTAPIError(RuntimeError):
    """A GPT turn failure with an explicit retry classification."""

    def __init__(self, message: str, *, retryable: bool):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code(message)


# Backward-compatible alias used throughout existing controllers/tests.
CodexAPIError = GPTAPIError


class GPTBackendClient(Protocol):
    """Minimal client surface used by GPT Visual / Direct controllers."""

    def start_episode(
        self,
        episode: int,
        task: str,
        instruction: str,
        task_recipe: str | None = None,
    ) -> None: ...

    def decide(
        self,
        content: list[dict[str, Any]],
        output_schema: dict[str, Any],
        history: Mapping[str, Any] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...

    def reset_episode(self) -> None: ...


def resolve_backend(value: str | None = None, *, model: str | None = None) -> str:
    """Honor explicit backends; in auto mode prefer Chat Completions unless Codex auth is configured."""
    del model
    raw = value if value is not None else os.environ.get("GPT_BACKEND", BACKEND_AUTO)
    backend = str(raw or BACKEND_AUTO).strip().lower() or BACKEND_AUTO
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported GPT backend {backend!r}; "
            f"expected one of: {', '.join(sorted(SUPPORTED_BACKENDS))}"
        )
    if backend == BACKEND_AUTO:
        if os.environ.get("GPT_CODEX_AUTH_HOME"):
            return BACKEND_CODEX
        return BACKEND_CHAT
    return backend


def build_developer_instructions(
    skill_root: Path,
    *,
    task: str,
    instruction: str,
    task_recipe: str = "",
    workspace: Path | None = None,
) -> str:
    """Assemble skill + optional recipe + episode header for one backend."""
    del task
    parts = [(skill_root / "SKILL.md").read_text(encoding="utf-8")]
    context_dir = skill_root / "context"
    if context_dir.is_dir():
        for path in sorted(context_dir.glob("*.md")):
            parts.append(path.read_text(encoding="utf-8"))
    recipe = str(task_recipe or "").strip()
    if recipe:
        parts.append(recipe)
    live_instruction = str(instruction or "").strip()
    if live_instruction:
        parts.append(
            "# Current language instruction\n\n"
            "This is the live episode instruction that the task description refers to "
            "as the current language instruction:\n\n"
            f"{live_instruction}"
        )
    episode_lines = [
        "# Active robot-manipulation episode",
        "The task description above is the official public task text, not live object truth.",
        "Return exactly one response conforming to the supplied JSON schema per turn.",
    ]
    if workspace is not None:
        episode_lines.insert(3, f"Working directory: {workspace}")
        episode_lines.insert(
            -1,
            "Use NOTES.md and scratch/ only when useful.",
        )
    parts.append("\n".join(episode_lines))
    return "\n\n".join(parts)


def normalize_usage(value: Mapping[str, Any]) -> dict[str, Any]:
    aliases = {
        "inputTokens": "prompt_tokens",
        "input_tokens": "prompt_tokens",
        "cachedInputTokens": "cached_input_tokens",
        "cached_input_tokens": "cached_input_tokens",
        "outputTokens": "completion_tokens",
        "output_tokens": "completion_tokens",
        "reasoningOutputTokens": "reasoning_tokens",
        "reasoning_output_tokens": "reasoning_tokens",
        "totalTokens": "total_tokens",
        "total_tokens": "total_tokens",
    }
    result: dict[str, Any] = {}
    details = value.get("input_tokens_details")
    if isinstance(details, Mapping):
        cached = details.get("cached_tokens")
        if isinstance(cached, (int, float)):
            result["cached_input_tokens"] = cached
    for key, item in value.items():
        name = aliases.get(str(key))
        if name is not None and isinstance(item, (int, float)):
            result[name] = item
    output_details = value.get("output_tokens_details")
    if isinstance(output_details, Mapping):
        reasoning = output_details.get("reasoning_tokens")
        if isinstance(reasoning, (int, float)):
            result["reasoning_tokens"] = reasoning
    if "total_tokens" not in result:
        prompt = result.get("prompt_tokens")
        completion = result.get("completion_tokens")
        if isinstance(prompt, (int, float)) and isinstance(completion, (int, float)):
            result["total_tokens"] = prompt + completion
    return result


def add_usage(target: dict[str, Any], usage: Mapping[str, Any]) -> None:
    for name, value in usage.items():
        if name.endswith("_tokens") and isinstance(value, (int, float)):
            target[name] = target.get(name, 0) + value


def status_code(message: str) -> int | None:
    lowered = message.lower()
    if any(
        marker in lowered
        for marker in ("rate limit", "ratelimit", "too many requests")
    ):
        return 429
    for code in (429, 500, 502, 503, 504):
        if str(code) in message:
            return code
    return None


def is_retryable(message: str) -> bool:
    lowered = message.lower()
    markers = (
        "429",
        "rate limit",
        "ratelimit",
        "too many requests",
        "500",
        "502",
        "503",
        "504",
        "overload",
        "timeout",
        "timed out",
        "connection",
        "stream",
        "temporarily unavailable",
        "stdout closed",
        "broken pipe",
        "high demand",
        "internalservererror",
        # Upstream image moderation intermittently flags plain simulator frames.
        "content_policy_violation",
    )
    return any(marker in lowered for marker in markers)


def create_gpt_client(
    backend: str | None = None,
    *,
    api_key: str,
    base_url: str,
    run_dir: Path,
    skill_root: Path,
    timeout_s: float = 900.0,
    codex_bin: str = "codex",
    live_image_window: int = 8,
    visual_replay_images: int = 4,
    model: str | None = None,
) -> Any:
    """Construct the selected backend client."""
    from .codex_backend.config import EFFORT, MODEL

    selected_model = model or os.environ.get("GPT_MODEL") or MODEL
    selected = resolve_backend(backend, model=selected_model)
    if selected == BACKEND_CODEX:
        from .codex_backend import CodexAppServerClient

        return CodexAppServerClient(
            executable=codex_bin,
            api_key=api_key,
            base_url=base_url,
            run_dir=run_dir,
            skill_root=skill_root,
            timeout_s=timeout_s,
            live_image_window=live_image_window,
            visual_replay_images=visual_replay_images,
            model=selected_model,
        )
    from .responses_backend import ResponsesAPIClient

    client_class = ResponsesAPIClient
    if selected == BACKEND_CHAT:
        from .chat_backend import ChatCompletionsClient

        client_class = ChatCompletionsClient
    return client_class(
        api_key=api_key,
        base_url=base_url,
        run_dir=run_dir,
        skill_root=skill_root,
        timeout_s=timeout_s,
        model=selected_model,
        reasoning_effort=EFFORT,
    )


__all__ = [
    "BACKEND_CODEX",
    "BACKEND_RESPONSES",
    "BACKEND_CHAT",
    "BACKEND_AUTO",
    "SUPPORTED_BACKENDS",
    "CodexAPIError",
    "GPTAPIError",
    "GPTBackendClient",
    "add_usage",
    "build_developer_instructions",
    "create_gpt_client",
    "is_retryable",
    "normalize_usage",
    "resolve_backend",
    "status_code",
]
