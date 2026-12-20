"""Talking to the local model server (llama-server, OpenAI-compatible API)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import PurePath
from typing import Callable, Optional


class LLMError(Exception):
    """The model server could not be reached or returned something unusable."""


@dataclass
class ChatResult:
    answer: str
    reasoning: str
    usage: "Usage"
    stopped: bool


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def chat_stream(
    server_url: str,
    model: str,
    messages: list[dict],
    on_token: Optional[Callable[[str], None]] = None,
    on_reasoning: Optional[Callable[[str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    timeout: float = 300,
    extra_body: Optional[dict] = None,
) -> ChatResult:
    """Send messages to the model and stream the reply.

    Pieces of the answer go to on_token as they arrive, pieces of the model's hidden reasoning go
    to on_reasoning. should_stop is checked between pieces; when it returns True the connection is
    closed, which also makes llama-server stop generating.

    Returns the answer, the reasoning, token usage and whether it was stopped early.
    """
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    request = urllib.request.Request(
        f"{server_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = Usage()
    stopped = False
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # Server-Sent Events: one "data: {...}" line per piece, "data: [DONE]" at the end.
            for raw_line in response:
                if should_stop and should_stop():
                    stopped = True
                    break
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: "):]
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("usage"):
                    usage.prompt_tokens = chunk["usage"].get("prompt_tokens", 0) or 0
                    usage.completion_tokens = chunk["usage"].get("completion_tokens", 0) or 0
                elif chunk.get("timings"):
                    usage.prompt_tokens = chunk["timings"].get("prompt_n", 0) or 0
                    usage.completion_tokens = chunk["timings"].get("predicted_n", 0) or 0
                if not chunk.get("choices"):
                    continue
                delta = chunk["choices"][0].get("delta") or {}
                reasoning = delta.get("reasoning_content")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    if on_reasoning:
                        on_reasoning(reasoning)
                text = delta.get("content")
                if text:
                    parts.append(text)
                    if on_token:
                        on_token(text)
    except urllib.error.URLError as error:
        raise LLMError(f"cannot reach the model at {server_url}: {error.reason}") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise LLMError(f"unexpected reply from the model server: {error}") from error
    return ChatResult("".join(parts).strip(), "".join(reasoning_parts).strip(), usage, stopped)


@dataclass
class ServerInfo:
    online: bool
    model_name: Optional[str] = None


def server_info(server_url: str, timeout: float = 2) -> ServerInfo:
    """Check whether llama-server is up and which model file it has loaded."""
    try:
        with urllib.request.urlopen(f"{server_url}/health", timeout=timeout) as response:
            if response.status != 200:
                return ServerInfo(online=False)
    except (urllib.error.URLError, OSError):
        return ServerInfo(online=False)
    name = None
    try:
        with urllib.request.urlopen(f"{server_url}/props", timeout=timeout) as response:
            props = json.loads(response.read())
        path = props.get("model_path") or ""
        if path:
            name = PurePath(path).name
            if name.lower().endswith(".gguf"):
                name = name[: -len(".gguf")]
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        pass
    return ServerInfo(online=True, model_name=name)


def count_tokens(server_url: str, text: str, timeout: float = 5) -> int:
    """Exact token count from llama-server's /tokenize; falls back to an estimate if it fails."""
    body = json.dumps({"content": text}).encode("utf-8")
    request = urllib.request.Request(f"{server_url}/tokenize", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return len(json.loads(response.read()).get("tokens", [])) or max(1, len(text) // 4)
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return max(1, len(text) // 4)


def embed(server_url: str, texts: list[str], timeout: float = 30) -> list[list[float]]:
    """Embedding vectors for texts, from a llama-server started with --embedding."""
    body = json.dumps({"input": texts, "model": "embed-model"}).encode("utf-8")
    request = urllib.request.Request(f"{server_url}/v1/embeddings", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read())
    except (urllib.error.URLError, OSError) as error:
        raise LLMError(f"cannot reach the embedding server at {server_url}: {getattr(error, 'reason', error)}") from error
    except json.JSONDecodeError as error:
        raise LLMError(f"unexpected reply from the embedding server: {error}") from error
    items = sorted(data.get("data", []), key=lambda d: d.get("index", 0))
    if len(items) != len(texts):
        raise LLMError("the embedding server returned the wrong number of vectors")
    return [item["embedding"] for item in items]
