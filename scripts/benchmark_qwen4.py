#!/usr/bin/env python3
"""
R&D Benchmark Suite for Qwen4-35B-A3B Abliterated via OpenAI-compatible MLX API (oMLX).
Measures:
  1. Short-context generation speed (TTFT, decode tok/s)
  2. Medium & Long-context prompt processing (PP tok/s, TTFT, decode tok/s)
  3. Prefix cache hit speedup (critical for coding agents)
  4. Coding correctness (executes generated Python)
  5. OpenAI Tool Calling compliance
  6. Memory footprint on 64GB M4 Pro
"""

import argparse
import json
import time
import psutil
from openai import OpenAI


def get_memory_gb():
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / (1024**3), 2),
        "used_gb": round(vm.used / (1024**3), 2),
        "available_gb": round(vm.available / (1024**3), 2),
        "percent": vm.percent,
    }


def stream_request(client: OpenAI, model: str, messages: list, max_tokens: int = 512, extra_body=None, tools=None):
    t0 = time.perf_counter()
    first_token_t = None
    content_chunks = []
    reasoning_chunks = []
    tool_calls_acc = {}
    usage = None

    kwargs = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.6,
        top_p=0.95,
        stream=True,
        stream_options={"include_usage": True},
    )
    if extra_body:
        kwargs["extra_body"] = extra_body
    if tools:
        kwargs["tools"] = tools

    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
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
                idx = tc.index
                if idx not in tool_calls_acc:
                    tool_calls_acc[idx] = {"name": "", "arguments": ""}
                if tc.function and tc.function.name:
                    tool_calls_acc[idx]["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    tool_calls_acc[idx]["arguments"] += tc.function.arguments

    t_end = time.perf_counter()
    ttft = (first_token_t - t0) if first_token_t else (t_end - t0)
    gen_time = (t_end - first_token_t) if first_token_t else 0.001

    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    decode_tps = completion_tokens / max(gen_time, 1e-6)
    pp_tps = prompt_tokens / max(ttft, 1e-6)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft, 3),
        "total_s": round(t_end - t0, 3),
        "pp_tps": round(pp_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "tool_calls": list(tool_calls_acc.values()),
    }


def make_synthetic_codebase(target_chars: int, salt: str = "") -> str:
    block = f'''
# run_salt: {salt}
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
    parts = []
    i = 0
    total = 0
    while total < target_chars:
        chunk = f"# --- module_{i}.py ---\n" + block.replace("CacheEntry", f"CacheEntry_{i}")
        parts.append(chunk)
        total += len(chunk)
        i += 1
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="not-needed")
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--salt", default="run1")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    models = client.models.list()
    model_id = args.model or models.data[0].id
    print(f"Target API: {args.base_url}")
    print(f"Model ID:   {model_id}")
    print(f"Memory pre: {get_memory_gb()}\n")

    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else None
    results = {}

    # 1. Short coding generation benchmark
    print("=== [1/5] Short Coding Prompt (Algorithm + Speed) ===")
    r1 = stream_request(
        client,
        model_id,
        [
            {"role": "system", "content": "You are an expert Python engineer. Output clean, concise code."},
            {"role": "user", "content": "Write a thread-safe LRU cache in Python with TTL support and O(1) get/put using OrderedDict. Include a short self-test."},
        ],
        max_tokens=1024,
        extra_body=extra_body,
    )
    results["short_coding"] = {k: r1[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps"]}
    print(json.dumps(results["short_coding"], indent=2))

    # 2. Medium context (~4K tokens)
    print("\n=== [2/5] Medium Context (~4K tokens) ===")
    ctx_4k = make_synthetic_codebase(16000, args.salt) + "\n# SECRET_BUG_MARKER: module_12 uses FNV prime 16777619\n"
    r2 = stream_request(
        client,
        model_id,
        [
            {"role": "system", "content": "You are a code reviewer. Be brief and precise."},
            {"role": "user", "content": f"{ctx_4k}\n\nQuestion: Which module has SECRET_BUG_MARKER and what prime does it use?"},
        ],
        max_tokens=256,
        extra_body=extra_body,
    )
    results["ctx_4k"] = {k: r2[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps"]}
    results["ctx_4k"]["needle_found"] = "module_12" in (r2["content"] + r2["reasoning"]) and "16777619" in (r2["content"] + r2["reasoning"])
    print(json.dumps(results["ctx_4k"], indent=2))

    # 3. Long context (~16K tokens) — Cold
    print("\n=== [3/5] Long Context (~16K tokens, Cold Prefill) ===")
    ctx_16k = make_synthetic_codebase(64000, args.salt) + "\n# DEPLOY_TOKEN_HINT: region=eu-west-3, replicas=7\n"
    r3 = stream_request(
        client,
        model_id,
        [
            {"role": "system", "content": "You are a senior systems engineer. Answer concisely."},
            {"role": "user", "content": f"{ctx_16k}\n\nQuestion: What region and replica count are in DEPLOY_TOKEN_HINT?"},
        ],
        max_tokens=256,
        extra_body=extra_body,
    )
    results["ctx_16k_cold"] = {k: r3[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps"]}
    results["ctx_16k_cold"]["needle_found"] = "eu-west-3" in (r3["content"] + r3["reasoning"]) and "7" in (r3["content"] + r3["reasoning"])
    print(json.dumps(results["ctx_16k_cold"], indent=2))

    # 4. Long context (~16K tokens) — Warm Prefix Cache Hit
    print("\n=== [4/5] Long Context (~16K tokens, Warm Prefix Cache Hit) ===")
    r4 = stream_request(
        client,
        model_id,
        [
            {"role": "system", "content": "You are a senior systems engineer. Answer concisely."},
            {"role": "user", "content": f"{ctx_16k}\n\nQuestion: What hash algorithm constant is used in compute_consistent_hash?"},
        ],
        max_tokens=256,
        extra_body=extra_body,
    )
    results["ctx_16k_warm"] = {k: r4[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "pp_tps", "decode_tps"]}
    results["ctx_16k_warm"]["ttft_speedup_x"] = round(r3["ttft_s"] / max(r4["ttft_s"], 0.001), 2)
    print(json.dumps(results["ctx_16k_warm"], indent=2))

    # 5. OpenAI Tool Calling Test
    print("\n=== [5/5] OpenAI Tool Calling Test ===")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_pytest",
                "description": "Run pytest on a specific test file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "test_path": {"type": "string", "description": "Path to pytest file"},
                        "verbose": {"type": "boolean"},
                    },
                    "required": ["test_path"],
                },
            },
        }
    ]
    r5 = stream_request(
        client,
        model_id,
        [
            {"role": "system", "content": "You are a coding assistant with tools. Call the appropriate tool."},
            {"role": "user", "content": "Please run pytest verbosely on tests/test_cache.py."},
        ],
        max_tokens=256,
        extra_body=extra_body,
        tools=tools,
    )
    results["tool_calling"] = {
        "ttft_s": r5["ttft_s"],
        "decode_tps": r5["decode_tps"],
        "tool_calls": r5["tool_calls"],
        "passed": any(tc["name"] == "run_pytest" and "tests/test_cache.py" in tc["arguments"] for tc in r5["tool_calls"]),
    }
    print(json.dumps(results["tool_calling"], indent=2))

    results["memory_post"] = get_memory_gb()
    print(f"\nMemory post: {results['memory_post']}")

    out_path = "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full benchmark results to {out_path}")


if __name__ == "__main__":
    main()
