"""Create an isolated Codex home for one RoboDojo run."""

from __future__ import annotations

import json
import os
from pathlib import Path


MODEL = "gpt-4o"
EFFORT = os.environ.get("GPT_REASONING_EFFORT", "medium").strip() or "medium"
if EFFORT not in {"low", "medium", "high", "xhigh"}:
    raise ValueError(
        "GPT_REASONING_EFFORT must be one of: low, medium, high, xhigh"
    )
PROVIDER = "openai_compatible"


def prepare_codex_home(root: Path, base_url: str, bearer_token: str, *, model: str = MODEL) -> Path:
    """Write the machine-local provider config Codex requires."""
    if not base_url:
        raise ValueError("OPENAI_BASE_URL is required for the Codex Responses API")
    if not bearer_token:
        raise ValueError("OPENAI_API_KEY is required for the Codex Responses API")
    home = root.resolve()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(home, 0o700)
    config = home / "config.toml"
    content = _config_text(base_url.rstrip("/"), bearer_token, model=model)
    needs_write = True
    if config.exists():
        existing = config.read_text(encoding="utf-8")
        # Codex may append workspace trust records after startup. Accept those
        # while still requiring the generated provider/model config verbatim.
        needs_write = existing != content and not existing.startswith(content)
    if needs_write:
        descriptor = os.open(
            config,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
    os.chmod(config, 0o600)
    return home


def _config_text(base_url: str, bearer_token: str, *, model: str = MODEL) -> str:
    quoted_url = json.dumps(base_url)
    quoted_token = json.dumps(bearer_token)
    auth_header = os.environ.get("GPT_API_AUTH_HEADER", "authorization").strip().lower()
    if auth_header not in {"authorization", "api-key"}:
        raise ValueError("GPT_API_AUTH_HEADER must be authorization or api-key")
    auth_config = (
        f'http_headers = {{ "api-key" = {quoted_token} }}'
        if auth_header == "api-key"
        else f"experimental_bearer_token = {quoted_token}"
    )
    return f"""model_provider = "{PROVIDER}"
model = {json.dumps(model)}
model_reasoning_effort = "{EFFORT}"
model_reasoning_summary = "auto"
service_tier = "default"
approval_policy = "never"
sandbox_mode = "workspace-write"
web_search = "disabled"

[shell_environment_policy]
inherit = "all"
exclude = ["OPENAI_API_KEY", "CODEX_API_KEY"]

[analytics]
enabled = false

[model_providers.{PROVIDER}]
name = "OpenAI-Compatible"
base_url = {quoted_url}
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
{auth_config}
request_max_retries = 0
stream_max_retries = 0
stream_idle_timeout_ms = 300000

[features]
shell_tool = true
view_image = true
"""
