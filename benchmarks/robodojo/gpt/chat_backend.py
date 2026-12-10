"""Stateless multimodal Chat Completions planner for compatible providers."""

import json
from collections.abc import Mapping

from .responses_backend.client import ResponsesAPIClient


class ChatCompletionsClient(ResponsesAPIClient):
    """Reuse episode artifacts, transport and retries with the chat wire format."""

    backend = "chat"
    endpoint = "chat/completions"
    api_name = "Chat Completions"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Providers choose their own reasoning defaults; no OpenAI effort is sent.
        self.reasoning_effort = None

    def _request_payload(self, content, output_schema, history=None):
        parts = []
        if history:
            parts.append({
                "type": "text",
                "text": "COMPACT EPISODE MEMORY. Recent guidance and execution "
                        "feedback only; not pending commands:\n"
                        + json.dumps(history, ensure_ascii=False, separators=(",", ":")),
            })
        for item in content:
            kind = item.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": str(item.get("text", ""))})
            elif kind == "image_url":
                image = item.get("image_url")
                if not isinstance(image, Mapping) or not image.get("url"):
                    raise ValueError("Chat image input is missing image_url.url")
                parts.append({"type": "image_url", "image_url": dict(image)})
            else:
                raise ValueError(f"Unsupported Chat input type: {kind}")
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.instructions},
                {"role": "user", "content": parts},
            ],
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "robot_guidance", "strict": True, "schema": output_schema},
            },
        }
