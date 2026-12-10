"""Persistent Codex app-server client for RoboDojo GPT planning."""

from __future__ import annotations

import atexit
import base64
import json
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from ..backend import (
    CodexAPIError,
    add_usage as _add_usage,
    build_developer_instructions,
    is_retryable as _is_retryable,
    normalize_usage as _normalize_usage,
)

from .config import EFFORT, MODEL, PROVIDER, prepare_codex_home


class _JsonRpcTransport:
    def __init__(
        self,
        command: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        stderr_path: Path,
    ) -> None:
        self._incoming: queue.Queue[dict[str, Any] | BaseException] = queue.Queue()
        self._responses: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._response_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._next_id = 1
        self._closed = False
        self._stderr = stderr_path.open("a", encoding="utf-8", buffering=1)
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            encoding="utf-8",
            errors="strict",
            bufsize=1,
            start_new_session=True,
        )
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Codex app-server stdio pipes are unavailable")
        self._stdin = self.process.stdin
        threading.Thread(target=self._read_stdout, daemon=True).start()

    def _read_stdout(self) -> None:
        try:
            for line in self.process.stdout:
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError as exc:
                    self._incoming.put(
                        RuntimeError(f"Non-JSON Codex app-server output: {exc}")
                    )
                    continue
                if not isinstance(message, dict):
                    self._incoming.put(RuntimeError("Codex emitted a non-object event"))
                    continue
                identifier = message.get("id")
                if identifier is not None and "method" not in message:
                    with self._response_lock:
                        destination = self._responses.get(int(identifier))
                    if destination is not None:
                        destination.put(message)
                        continue
                self._incoming.put(message)
        except BaseException as exc:
            self._incoming.put(exc)
        finally:
            with self._response_lock:
                for destination in self._responses.values():
                    try:
                        destination.put_nowait(
                            {
                                "error": {
                                    "message": (
                                        "Codex app-server stdout closed; "
                                        "inspect codex_stderr.log"
                                    )
                                }
                            }
                        )
                    except queue.Full:
                        pass
            self._incoming.put(EOFError("Codex app-server stdout closed"))

    def request(self, method: str, params: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        with self._response_lock:
            identifier = self._next_id
            self._next_id += 1
            destination: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._responses[identifier] = destination
        try:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": identifier,
                    "method": method,
                    "params": params,
                }
            )
            try:
                response = destination.get(timeout=timeout_s)
            except queue.Empty as exc:
                raise TimeoutError(f"Timed out waiting for Codex RPC {method}") from exc
            if "error" in response:
                raise RuntimeError(f"Codex RPC {method} failed: {response['error']}")
            result = response.get("result", {})
            if not isinstance(result, dict):
                raise RuntimeError(f"Codex RPC {method} returned an invalid result")
            return result
        finally:
            with self._response_lock:
                self._responses.pop(identifier, None)

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def next_event(self, timeout_s: float) -> dict[str, Any]:
        try:
            event = self._incoming.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError("Timed out waiting for a Codex turn event") from exc
        if isinstance(event, BaseException):
            raise event
        return event

    def reject_request(self, event: Mapping[str, Any]) -> None:
        self._send(
            {
                "jsonrpc": "2.0",
                "id": event["id"],
                "error": {
                    "code": -32601,
                    "message": "RoboDojo Codex policy exposes no host-side dynamic tools",
                },
            }
        )

    def _send(self, message: dict[str, Any]) -> None:
        if self._closed or self.process.poll() is not None:
            raise EOFError("Codex app-server is not running")
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._write_lock:
            self._stdin.write(line)
            self._stdin.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=5)
        self._stderr.close()


class CodexAppServerClient:
    """One Codex process per evaluation run and one thread per episode."""

    model = MODEL

    def __init__(
        self,
        *,
        executable: str,
        base_url: str,
        api_key: str,
        run_dir: Path,
        skill_root: Path,
        timeout_s: float = 900.0,
        live_image_window: int = 8,
        visual_replay_images: int = 8,
        model: str = MODEL,
    ) -> None:
        self.model = model
        auth_home = os.environ.get("GPT_CODEX_AUTH_HOME", "").strip()
        if not api_key and not auth_home:
            raise ValueError("OPENAI_API_KEY is required")
        if not 1 <= live_image_window <= 16:
            raise ValueError(
                "live_image_window must be in 1..16 for at most three images per turn"
            )
        if not 0 <= visual_replay_images <= 12:
            raise ValueError("visual_replay_images must be in 0..12")
        resolved = shutil.which(executable)
        if resolved is None and Path(executable).is_file():
            resolved = str(Path(executable).resolve())
        if resolved is None:
            raise ValueError(
                f"Codex executable not found: {executable}. Set CODEX_BIN to the binary."
            )
        self.executable = resolved
        self.provider = "openai" if auth_home else PROVIDER
        self.base_url = "" if auth_home else base_url.rstrip("/")
        self.url = None if auth_home else self.base_url + "/responses"
        self.run_dir = run_dir.resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.skill_root = skill_root.resolve()
        self.timeout_s = float(timeout_s)
        self.live_image_window = int(live_image_window)
        self.visual_replay_images = int(visual_replay_images)
        self._temporary_auth_home = None
        if auth_home:
            # Keep per-worker databases local; shared filesystems can stall SQLite.
            source_home = Path(auth_home).expanduser().resolve()
            if not (source_home / "auth.json").is_file():
                raise ValueError("GPT_CODEX_AUTH_HOME must contain a logged-in auth.json")
            self.codex_home = Path(tempfile.mkdtemp(prefix="robodojo-codex-"))
            self._temporary_auth_home = self.codex_home
            (self.codex_home / "auth.json").symlink_to(source_home / "auth.json")
            (self.codex_home / "config.toml").write_text(
                'model_provider = "openai"\n'
                'approval_policy = "never"\n'
                'sandbox_mode = "workspace-write"\n'
                'web_search = "disabled"\n'
                'cli_auth_credentials_store = "file"\n'
                '[analytics]\nenabled = false\n'
                '[features]\napps = false\n', encoding="utf-8",
            )
        else:
            self.codex_home = prepare_codex_home(
                self.run_dir / "codex_home", self.base_url, api_key, model=self.model,
            )
        self.transport: _JsonRpcTransport | None = None
        self.thread_id: str | None = None
        self.workspace: Path | None = None
        self._episode_context: tuple[int, str, str, str] | None = None
        self._live_image_groups = 0
        self._needs_history_replay = False
        self._recent_image_groups: list[list[dict[str, Any]]] = []
        self._pending_replay_images: list[dict[str, Any]] = []
        self.last_context_refresh: dict[str, Any] | None = None
        try:
            self.version = self._version()
            self._launch()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _version(self) -> str:
        result = subprocess.run(
            [self.executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=min(120.0, self.timeout_s),
            check=True,
        )
        return result.stdout.strip()

    def _launch(self) -> None:
        self._close_transport()
        command = [self.executable]
        if "app-server" not in Path(self.executable).name:
            command.append("app-server")
        command.extend(["--stdio", "--strict-config"])
        environment = dict(os.environ)
        environment["CODEX_HOME"] = str(self.codex_home)
        if self.provider == "openai":
            # Do not let unrelated API credentials override the user's login.
            for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
                environment.pop(name, None)
            command.extend(["-c", 'model_provider="openai"'])
        self.transport = _JsonRpcTransport(
            command,
            cwd=self.run_dir,
            env=environment,
            stderr_path=self.run_dir / "codex_stderr.log",
        )
        self.transport.request(
            "initialize",
            {
                "clientInfo": {"name": "robodojo-gpt", "version": "1"},
                "capabilities": {"experimentalApi": True},
            },
            self.timeout_s,
        )
        self.transport.notify("initialized", {})

    def start_episode(
        self,
        episode: int,
        task: str,
        instruction: str,
        task_recipe: str | None = None,
    ) -> None:
        recipe = str(task_recipe or "").strip()
        context = (int(episode), str(task), str(instruction), recipe)
        if self.thread_id is not None and self._episode_context == context:
            return
        self.reset_episode()
        workspace = self.run_dir / f"episode_{episode:04d}" / "codex_workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        skill_destination = workspace / ".agents" / "skills" / self.skill_root.name
        skill_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.skill_root, skill_destination, dirs_exist_ok=True)
        (workspace / "scratch").mkdir(exist_ok=True)
        notes = workspace / "NOTES.md"
        if not notes.exists():
            notes.write_text(
                "# Episode notes\n",
                encoding="utf-8",
            )
        if recipe:
            (workspace / "TASK_RECIPE.md").write_text(recipe + "\n", encoding="utf-8")
        prompt = self._developer_instructions(
            task, instruction, workspace, task_recipe=recipe
        )
        assert self.transport is not None
        result = self.transport.request(
            "thread/start",
            {
                "cwd": str(workspace),
                "model": self.model,
                "modelProvider": self.provider,
                "config": {"model_reasoning_effort": EFFORT},
                "developerInstructions": prompt,
                "ephemeral": False,
                "allowProviderModelFallback": False,
                "approvalPolicy": "never",
                "runtimeWorkspaceRoots": [str(workspace)],
            },
            self.timeout_s,
        )
        returned_model = result.get("model")
        returned_effort = result.get("reasoningEffort")
        if returned_model not in (None, self.model) or returned_effort not in (None, EFFORT):
            raise RuntimeError(
                f"Codex resolved {returned_model}/{returned_effort}; "
                f"required {self.model}/{EFFORT}"
            )
        thread = result.get("thread")
        if not isinstance(thread, Mapping) or not thread.get("id"):
            raise RuntimeError(f"Codex thread/start returned no thread: {result}")
        self.thread_id = str(thread["id"])
        self.workspace = workspace
        self._episode_context = context
        self._live_image_groups = 0
        self._needs_history_replay = False
        self._recent_image_groups = []
        self._pending_replay_images = []
        self.last_context_refresh = None
        self._write_worker_record(prompt)

    def _developer_instructions(
        self,
        task: str,
        instruction: str,
        workspace: Path,
        *,
        task_recipe: str = "",
    ) -> str:
        return build_developer_instructions(
            self.skill_root,
            task=task,
            instruction=instruction,
            task_recipe=task_recipe,
            workspace=workspace,
        )

    def decide(
        self,
        content: list[dict[str, Any]],
        output_schema: dict[str, Any],
        history: Mapping[str, Any] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.thread_id is None or self.transport is None:
            raise RuntimeError("Codex episode thread has not been started")
        started = time.monotonic()
        current_content = content
        if not self._needs_history_replay:
            self.last_context_refresh = None
        has_images = any(item.get("type") == "image_url" for item in content)
        if has_images and self._live_image_groups >= self.live_image_window:
            self._restart_episode_thread("live_image_window")
        if self._needs_history_replay:
            replay_content: list[dict[str, Any]] = []
            if history:
                replay_content.append(
                    {
                    "type": "text",
                    "text": (
                        "COMPACT EPISODE MEMORY. Older live images and detailed "
                        "actions were omitted during a context refresh. The stage "
                        "summary and recent actions are reference history, never "
                        "pending commands:\n"
                        + json.dumps(history, ensure_ascii=False, separators=(",", ":"))
                    ),
                    }
                )
            if self._pending_replay_images:
                replay_content.append(
                    {
                        "type": "text",
                        "text": (
                            "RETAINED VISUAL HISTORY. These images are selected "
                            "pre-refresh observations, not the current state. Use "
                            "them only for short-term motion and grasp continuity."
                        ),
                    }
                )
                for image in self._pending_replay_images:
                    decision = image.get("decision", "unknown")
                    camera = image.get("camera_name", "camera")
                    replay_content.extend(
                        [
                            {
                                "type": "text",
                                "text": (
                                    f"Retained decision {decision} {camera} "
                                    "(historical, not current):"
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": image["url"],
                                    "detail": image.get("detail", "high"),
                                },
                            },
                        ]
                    )
            content = [*replay_content, *content]
        try:
            result = self.transport.request(
                "turn/start",
                {
                    "threadId": self.thread_id,
                    "cwd": str(self.workspace),
                    "approvalPolicy": "never",
                    "input": _codex_input(content),
                    "outputSchema": output_schema,
                    "effort": EFFORT,
                },
                self.timeout_s,
            )
            turn = result.get("turn")
            if not isinstance(turn, Mapping) or not turn.get("id"):
                raise RuntimeError(f"Codex turn/start returned no turn: {result}")
            turn_id = str(turn["id"])
            self._needs_history_replay = False
            self._pending_replay_images = []
            if has_images:
                self._live_image_groups += 1
                self._remember_image_group(current_content)
            return self._wait_for_turn(turn_id, started)
        except CodexAPIError:
            raise
        except (TimeoutError, EOFError, BrokenPipeError, OSError, RuntimeError) as exc:
            message = f"Codex app-server error: {exc}"
            raise CodexAPIError(message, retryable=_is_retryable(message)) from exc

    def save_observation_image(
        self, decision: int, camera_name: str, data_url: str
    ) -> str | None:
        """Save the exact attached JPEG so native Codex tools can reopen it."""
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

    def _wait_for_turn(self, turn_id: str, started: float) -> dict[str, Any]:
        assert self.transport is not None
        answer: str | None = None
        usage: dict[str, Any] = {}
        model_calls = 0
        deadline = started + self.timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for Codex turn {turn_id}")
            event = self.transport.next_event(remaining)
            method = event.get("method")
            params = event.get("params", {})
            if "id" in event and method:
                self.transport.reject_request(event)
                continue
            if not isinstance(params, Mapping):
                continue
            if params.get("threadId") not in (None, self.thread_id):
                continue
            if params.get("turnId", turn_id) != turn_id:
                continue
            if method == "thread/tokenUsage/updated":
                token_usage = params.get("tokenUsage", {})
                if isinstance(token_usage, Mapping):
                    last = token_usage.get("last")
                    latest = _normalize_usage(
                        last if isinstance(last, Mapping) else token_usage
                    )
                    if latest:
                        _add_usage(usage, latest)
                        model_calls += 1
                continue
            if method == "item/completed":
                item = params.get("item", {})
                if (
                    isinstance(item, Mapping)
                    and item.get("type") == "agentMessage"
                    and item.get("phase") in (None, "final_answer")
                ):
                    answer = str(item.get("text", ""))
                continue
            if method != "turn/completed":
                continue
            completed = params.get("turn", {})
            if not isinstance(completed, Mapping) or str(completed.get("id")) != turn_id:
                continue
            if completed.get("status") != "completed":
                error = completed.get("error")
                message = f"Codex turn failed: {error}"
                # The service can drop a turn without returning a status or a
                # message. Let the planner retry the same observation.
                empty_service_error = (
                    completed.get("status") == "failed"
                    and isinstance(error, Mapping)
                    and error.get("codexErrorInfo") == "other"
                    and error.get("message") == ""
                    and not error.get("additionalDetails")
                    and not error.get("misalignment")
                )
                raise CodexAPIError(message, retryable=empty_service_error or _is_retryable(message))
            if answer is None:
                raise CodexAPIError(
                    "Codex completed without a final action", retryable=False
                )
            return {
                "id": turn_id,
                "model": self.model,
                "usage": usage,
                "model_calls": max(model_calls, 1),
                "choices": [{"message": {"content": answer}}],
            }

    def recover(self) -> None:
        self._restart_episode_thread("transport_recovery")

    def _restart_episode_thread(self, reason: str) -> None:
        context = self._episode_context
        if context is None:
            return
        dropped_groups = self._live_image_groups
        replay_images = self._select_replay_images()
        self.reset_episode()
        if self.transport is None or self.transport.process.poll() is not None:
            self._launch()
        self.start_episode(*context)
        self._needs_history_replay = True
        self._pending_replay_images = replay_images
        self.last_context_refresh = {
            "reason": reason,
            "dropped_live_image_groups": dropped_groups,
            "live_image_window": self.live_image_window,
            "replayed_images": len(replay_images),
            "new_thread_id": self.thread_id,
        }

    def _remember_image_group(self, content: list[dict[str, Any]]) -> None:
        group: list[dict[str, Any]] = []
        for item in content:
            if item.get("type") != "image_url":
                continue
            image = item.get("image_url", {})
            if not isinstance(image, Mapping) or not image.get("url"):
                continue
            group.append(
                {
                    "url": str(image["url"]),
                    "detail": image.get("detail", "high"),
                    "decision": item.get("decision", "unknown"),
                    "camera_name": item.get("camera_name", "camera"),
                }
            )
        if not group:
            return
        self._recent_image_groups.append(group)
        self._recent_image_groups = self._recent_image_groups[
            -self.live_image_window :
        ]

    def _select_replay_images(self) -> list[dict[str, Any]]:
        remaining = self.visual_replay_images
        if remaining <= 0:
            return []
        chunks: list[list[dict[str, Any]]] = []
        camera_priority = {"head_camera": 0, "left_camera": 1, "right_camera": 2}
        for group in reversed(self._recent_image_groups):
            if remaining <= 0:
                break
            ordered = sorted(
                group,
                key=lambda image: camera_priority.get(
                    str(image.get("camera_name")), 3
                ),
            )
            chosen = ordered[:remaining]
            chunks.append(chosen)
            remaining -= len(chosen)
        return [image for chunk in reversed(chunks) for image in chunk]

    def reset_episode(self) -> None:
        if self.thread_id is not None and self.transport is not None:
            try:
                self.transport.request(
                    "thread/unsubscribe",
                    {"threadId": self.thread_id},
                    min(self.timeout_s, 30.0),
                )
            except Exception:
                pass
        self.thread_id = None
        self.workspace = None
        self._episode_context = None
        self._live_image_groups = 0
        self._needs_history_replay = False
        self._recent_image_groups = []
        self._pending_replay_images = []

    def _write_worker_record(self, prompt: str) -> None:
        assert self.workspace is not None
        record = {
            "backend": "codex",
            "model": self.model,
            "provider": self.provider,
            "reasoning_effort": EFFORT,
            "codex_version": self.version,
            "thread_id": self.thread_id,
            "pid": self.transport.process.pid if self.transport is not None else None,
            "responses_endpoint": self.url,
            "developer_instructions_chars": len(prompt),
        }
        (self.workspace / "worker.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _close_transport(self) -> None:
        if self.transport is not None:
            self.transport.close()
        self.transport = None
        self.thread_id = None

    def close(self) -> None:
        self.reset_episode()
        self._close_transport()
        if self._temporary_auth_home is not None:
            shutil.rmtree(self._temporary_auth_home, ignore_errors=True)
            self._temporary_auth_home = None


def _codex_input(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in content:
        kind = item.get("type")
        if kind == "text":
            result.append({"type": "text", "text": str(item.get("text", ""))})
        elif kind == "image_url":
            image = item.get("image_url", {})
            if not isinstance(image, Mapping) or not image.get("url"):
                raise ValueError("Codex image input is missing image_url.url")
            result.append(
                {
                    "type": "image",
                    "url": str(image["url"]),
                    "detail": image.get("detail"),
                }
            )
        else:
            raise ValueError(f"Unsupported Codex input type: {kind}")
    return result


