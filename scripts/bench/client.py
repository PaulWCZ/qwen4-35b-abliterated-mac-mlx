"""Shared OpenAI streaming client, timing helpers, and memory telemetry (DRY)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import psutil
from openai import OpenAI

DEFAULT_BASE_URL = "http://127.0.0.1:8088/v1"
DEFAULT_API_KEY = "local"
BENCHMARKS_DIR = Path(__file__).resolve().parent.parent.parent / "benchmarks"


def get_memory_gb() -> dict[str, float]:
    """Return host unified memory snapshot in GiB."""
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / (1024**3), 2),
        "used_gb": round(vm.used / (1024**3), 2),
        "available_gb": round(vm.available / (1024**3), 2),
        "percent": vm.percent,
    }


def make_client(base_url: str = DEFAULT_BASE_URL, api_key: str = DEFAULT_API_KEY) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def resolve_model(client: OpenAI, model: str | None = None) -> str:
    """Return explicit model ID or discover the primary served model."""
    if model:
        return model
    models = client.models.list().data
    if not models:
        raise RuntimeError("No models reported by server at /v1/models.")
    return models[0].id


def warmup(client: OpenAI, model: str) -> None:
    """Send a minimal request to ensure kernels and caches are warm."""
    client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Say OK"}],
        max_tokens=8,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def stream_chat(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
    extra_body: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stream a chat completion and return exact TTFT, prefill/decode tok/s, and outputs."""
    t0 = time.perf_counter()
    first_token_t: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tool_calls_acc: dict[int, dict[str, str]] = {}
    usage = None

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    if tools:
        kwargs["tools"] = tools

    for chunk in client.chat.completions.create(**kwargs):
        if chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        rc = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
        if rc:
            if first_token_t is None:
                first_token_t = time.perf_counter()
            reasoning_chunks.append(rc)
        if delta.content:
            if first_token_t is None:
                first_token_t = time.perf_counter()
            content_chunks.append(delta.content)
        if delta.tool_calls:
            if first_token_t is None:
                first_token_t = time.perf_counter()
            for tc in delta.tool_calls:
                acc = tool_calls_acc.setdefault(tc.index, {"name": "", "arguments": ""})
                if tc.function and tc.function.name:
                    acc["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    acc["arguments"] += tc.function.arguments

    t_end = time.perf_counter()
    ttft = (first_token_t - t0) if first_token_t is not None else (t_end - t0)
    gen_time = max((t_end - first_token_t) if first_token_t is not None else 1e-6, 1e-6)

    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft, 3),
        "ttft_ms": round(ttft * 1000, 0),
        "wall_s": round(t_end - t0, 3),
        "pp_tps": round(prompt_tokens / max(ttft, 1e-6), 1),
        "decode_tps": round(completion_tokens / gen_time, 1),
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "tool_calls": list(tool_calls_acc.values()),
    }


def save_json(data: dict[str, Any], filename: str) -> Path:
    """Persist benchmark results under benchmarks/ and return the output path."""
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCHMARKS_DIR / filename
    out.write_text(json.dumps(data, indent=2) + "\n")
    return out
