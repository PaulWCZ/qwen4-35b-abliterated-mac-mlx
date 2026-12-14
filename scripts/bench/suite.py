"""Throughput, long-context, warm prefix-cache, and tool-calling benchmark suite."""
from __future__ import annotations

import json
from typing import Any

from .client import get_memory_gb, make_client, resolve_model, save_json, stream_chat, warmup


def _make_synthetic_codebase(target_chars: int, salt: str) -> str:
    block = f'''
# salt: {salt}
class CacheEntry:
    def __init__(self, key: str, value: bytes, ttl: float, version: int):
        self.key = key
        self.value = value
        self.ttl = ttl
        self.version = version

    def is_expired(self, now: float) -> bool:
        return now >= self.ttl

def compute_consistent_hash(key: str, buckets: int) -> int:
    h = 2166136261
    for b in key.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h % max(buckets, 1)
'''
    parts, total, i = [], 0, 0
    while total < target_chars:
        chunk = f"# --- module_{i}.py ---\n" + block.replace("CacheEntry", f"CacheEntry_{i}")
        parts.append(chunk)
        total += len(chunk)
        i += 1
    return "\n".join(parts)


def run_suite(
    *,
    base_url: str,
    model: str | None = None,
    no_thinking: bool = True,
    salt: str = "run1",
    out_file: str | None = None,
) -> dict[str, Any]:
    client = make_client(base_url)
    model_id = resolve_model(client, model)
    warmup(client, model_id)

    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if no_thinking else None
    results: dict[str, Any] = {"model": model_id, "memory_pre": get_memory_gb()}
    print(f"Target API: {base_url} | Model: {model_id}")

    # 1. Short coding generation (1,024 tokens)
    r1 = stream_chat(
        client, model_id,
        [
            {"role": "system", "content": "You are an expert Python engineer. Output clean, concise code."},
            {"role": "user", "content": "Write a thread-safe LRU cache in Python with TTL support and O(1) get/put using OrderedDict. Include a short self-test."},
        ],
        max_tokens=1024, temperature=0.6, extra_body=extra_body,
    )
    results["short_coding"] = {k: r1[k] for k in ("prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps")}
    print("[1/5] Short coding:", results["short_coding"])

    # 2. Medium context (~5.6K tokens)
    ctx_4k = _make_synthetic_codebase(16000, salt) + "\n# SECRET_BUG_MARKER: module_12 uses FNV prime 16777619\n"
    r2 = stream_chat(
        client, model_id,
        [
            {"role": "system", "content": "You are a code reviewer. Be brief and precise."},
            {"role": "user", "content": f"{ctx_4k}\n\nQuestion: Which module has SECRET_BUG_MARKER and what prime does it use?"},
        ],
        max_tokens=256, temperature=0.6, extra_body=extra_body,
    )
    results["ctx_medium"] = {
        **{k: r2[k] for k in ("prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps")},
        "needle_found": "12" in (r2["content"] + r2["reasoning"]) and "16777619" in (r2["content"] + r2["reasoning"]),
    }
    print("[2/5] Medium context:", results["ctx_medium"])

    # 3. Long context (~22K tokens) — Cold Prefill
    ctx_16k = _make_synthetic_codebase(64000, salt) + "\n# DEPLOY_TOKEN_HINT: region=eu-west-3, replicas=7\n"
    r3 = stream_chat(
        client, model_id,
        [
            {"role": "system", "content": "You are a senior systems engineer. Answer concisely."},
            {"role": "user", "content": f"{ctx_16k}\n\nQuestion: What region and replica count are in DEPLOY_TOKEN_HINT?"},
        ],
        max_tokens=256, temperature=0.6, extra_body=extra_body,
    )
    results["ctx_long_cold"] = {
        **{k: r3[k] for k in ("prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps")},
        "needle_found": "eu-west-3" in (r3["content"] + r3["reasoning"]) and "7" in (r3["content"] + r3["reasoning"]),
    }
    print("[3/5] Long context (cold):", results["ctx_long_cold"])

    # 4. Long context (~22K tokens) — Warm Prefix Cache Hit
    r4 = stream_chat(
        client, model_id,
        [
            {"role": "system", "content": "You are a senior systems engineer. Answer concisely."},
            {"role": "user", "content": f"{ctx_16k}\n\nQuestion: What hash algorithm constant is used in compute_consistent_hash?"},
        ],
        max_tokens=256, temperature=0.6, extra_body=extra_body,
    )
    results["ctx_long_warm"] = {
        **{k: r4[k] for k in ("prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps")},
        "ttft_speedup_x": round(r3["ttft_s"] / max(r4["ttft_s"], 0.001), 2),
    }
    print("[4/5] Long context (warm):", results["ctx_long_warm"])

    # 5. OpenAI Tool Calling
    tools = [{
        "type": "function",
        "function": {
            "name": "run_pytest",
            "description": "Run pytest on a specific test file",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_path": {"type": "string"},
                    "verbose": {"type": "boolean"},
                },
                "required": ["test_path"],
            },
        },
    }]
    r5 = stream_chat(
        client, model_id,
        [
            {"role": "system", "content": "You are a coding assistant with tools. Call the appropriate tool."},
            {"role": "user", "content": "Please run pytest verbosely on tests/test_cache.py."},
        ],
        max_tokens=256, temperature=0.0, extra_body=extra_body, tools=tools,
    )
    results["tool_calling"] = {
        "ttft_s": r5["ttft_s"],
        "decode_tps": r5["decode_tps"],
        "tool_calls": r5["tool_calls"],
        "passed": any(tc["name"] == "run_pytest" and "tests/test_cache.py" in tc["arguments"] for tc in r5["tool_calls"]),
    }
    print("[5/5] Tool calling:", results["tool_calling"])

    results["memory_post"] = get_memory_gb()
    if out_file:
        path = save_json(results, out_file)
        print(f"Saved results to {path}")
    else:
        print(json.dumps(results, indent=2))
    return results
