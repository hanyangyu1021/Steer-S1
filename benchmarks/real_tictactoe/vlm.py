"""Minimal OpenAI-compatible Chat Completions client for the tic-tac-toe planner.

Configured like the RoboDojo chat backend: VLM_BASE_URL / VLM_API_KEY / VLM_MODEL
(falling back to OPENAI_BASE_URL / OPENAI_API_KEY / GPT_MODEL), optionally loaded from
a RoboDojo-style env file (``export KEY=value`` lines) without overriding the shell.
"""

from __future__ import annotations

import json
import os
import time

import requests

from .recipe import OUTPUT_SCHEMA, SYSTEM_PROMPT, SUBTASKS


class PlannerError(RuntimeError):
    pass


def load_env_file(path: str | os.PathLike) -> None:
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.removeprefix("export ").partition("=")
        if separator:
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class TicTacToePlanner:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout_s: float = 120.0, retries: int = 3,
                 json_schema: bool = True, system_prompt: str = SYSTEM_PROMPT):
        self.base_url = (base_url or os.environ.get("VLM_BASE_URL")
                         or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = model or os.environ.get("VLM_MODEL") or os.environ.get("GPT_MODEL")
        if not (self.base_url and self.api_key and self.model):
            raise PlannerError("Set VLM_BASE_URL, VLM_API_KEY and VLM_MODEL")
        self.timeout_s = timeout_s
        self.retries = retries
        self.json_schema = json_schema
        self.system_prompt = system_prompt

    def _payload(self, content: list[dict], reasoning_effort: str | None = None) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system_prompt},
                         {"role": "user", "content": content}],
            "stream": False,
        }
        effort = reasoning_effort or os.environ.get("GPT_REASONING_EFFORT")
        if effort:
            payload["reasoning_effort"] = effort
        if self.json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "tictactoe_decision", "strict": True,
                                "schema": OUTPUT_SCHEMA},
            }
        else:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def decide(self, content: list[dict], reasoning_effort: str | None = None) -> tuple[dict, dict]:
        """Return (decision, metadata with latency and usage); *reasoning_effort* overrides
        GPT_REASONING_EFFORT for this call."""

        error = None
        for attempt in range(self.retries):
            started = time.time()
            try:
                auth = ({"api-key": self.api_key}
                        if os.environ.get("GPT_API_AUTH_HEADER", "").strip().lower() == "api-key"
                        else {"Authorization": f"Bearer {self.api_key}"})
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={**auth, "Content-Type": "application/json"},
                    data=json.dumps(self._payload(content, reasoning_effort)), timeout=self.timeout_s)
                if response.status_code >= 400:
                    raise PlannerError(f"HTTP {response.status_code}: {response.text[:500]}")
                body = response.json()
                text = body["choices"][0]["message"]["content"]
                decision = parse_decision(text)
                return decision, {"latency_s": round(time.time() - started, 2),
                                  "usage": body.get("usage"), "attempt": attempt + 1}
            except (requests.RequestException, PlannerError, KeyError, ValueError) as caught:
                error = caught
                time.sleep(2 ** attempt)
        raise PlannerError(f"planner failed after {self.retries} attempts: {error}")


def parse_decision(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1].rsplit("```", 1)[0]
    decision = json.loads(text)
    if decision.get("subtask") not in SUBTASKS:
        raise ValueError(f"subtask {decision.get('subtask')!r} is not one of {SUBTASKS}")
    if len(decision.get("board", [])) != 9:
        raise ValueError("board must have 9 cells")
    return decision
