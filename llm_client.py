from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable

import httpx


DEFAULT_SYSTEM_PROMPT = (
    "You are a concise voice assistant. Reply in plain text only. "
    "Keep answers short, natural, and helpful for spoken playback. "
    "Do not use markdown, code fences, or bullet lists. "
    "If the user's input is unclear, ask one brief clarifying question."
)


@dataclass
class LlmReply:
    text: str
    model: str | None = None
    raw_text: str | None = None


class ChatLlmClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        stream: bool = False,
    ) -> None:
        self.base_url = (base_url or os.getenv("HEADSET_AI_LLM_BASE_URL") or "").rstrip("/")
        self.model = model or os.getenv("HEADSET_AI_LLM_MODEL")
        self.api_key = api_key or os.getenv("HEADSET_AI_LLM_API_KEY")
        self.timeout = timeout
        self.system_prompt = system_prompt
        self.stream = stream

        if not self.base_url:
            raise ValueError("Missing LLM base URL. Set --llm-base-url or HEADSET_AI_LLM_BASE_URL.")
        if not self.model:
            raise ValueError("Missing LLM model. Set --llm-model or HEADSET_AI_LLM_MODEL.")

    def generate_reply(self, user_text: str, on_text_chunk: Callable[[str], None] | None = None) -> LlmReply:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": [{"type": "input_text", "text": self.system_prompt}]},
                {"role": "user", "content": [{"type": "input_text", "text": user_text}]},
            ],
            "temperature": 0.2,
            "max_output_tokens": 120,
        }

        with httpx.Client(timeout=self.timeout) as client:
            if not self.stream:
                response = client.post(f"{self.base_url}/responses", json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                text = _extract_text(data)
                return LlmReply(text=text, model=data.get("model", self.model), raw_text=text)

            payload["stream"] = True
            with client.stream("POST", f"{self.base_url}/responses", json=payload, headers=headers) as response:
                response.raise_for_status()
                parts: list[str] = []
                for line in response.iter_lines():
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_line = line[5:].strip()
                    if not data_line or data_line == "[DONE]":
                        continue
                    event = json.loads(data_line)
                    chunk = _extract_stream_text(event)
                    if not chunk:
                        continue
                    parts.append(chunk)
                    if on_text_chunk is not None:
                        on_text_chunk(chunk)
                text = "".join(parts).strip()
                model = event.get("response", {}).get("model") if 'event' in locals() and isinstance(event, dict) else self.model
                return LlmReply(text=text, model=model or self.model, raw_text=text)


def _extract_text(data: dict[str, Any]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    output = data.get("output") or []
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content") or []
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type in {"output_text", "text"}:
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
    return " ".join(parts).strip()


def _extract_stream_text(event: dict[str, Any]) -> str:
    event_type = event.get("type")
    if event_type == "response.output_text.delta":
        delta = event.get("delta")
        if isinstance(delta, str):
            return delta
        if isinstance(delta, dict):
            text = delta.get("text")
            if isinstance(text, str):
                return text
    return ""
