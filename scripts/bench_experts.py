#!/usr/bin/env python3
"""
Benchmark Eq. 4 MoE active-expert scaling (k=6, 8, 12, 16) on Qwen4-35B-A3B Abliterated.
Measures raw speed (no-thinking), hard coding end-to-end time + tokens + pass/fail (thinking=high),
and Tool JSON compliance.
"""
import argparse
import json
import time
from openai import OpenAI


def run_stream(client, model, messages, max_tokens=1024, temp=0.0, extra_body=None, tools=None):
    t0 = time.perf_counter()
    t1 = None
    content, reasoning = [], []
    tool_calls = {}
    usage = None
    kw = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temp,
        stream=True,
        stream_options={"include_usage": True},
    )
    if extra_body:
        kw["extra_body"] = extra_body
    if tools:
        kw["tools"] = tools
    for ch in client.chat.completions.create(**kw):
        if ch.usage:
            usage = ch.usage
        if not ch.choices:
            continue
        d = ch.choices[0].delta
        rc = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
        if rc:
            if t1 is None:
                t1 = time.perf_counter()
            reasoning.append(rc)
        if d.content:
            if t1 is None:
                t1 = time.perf_counter()
            content.append(d.content)
        if d.tool_calls:
            if t1 is None:
                t1 = time.perf_counter()
            for tc in d.tool_calls:
                idx = tc.index
                tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                if tc.function and tc.function.name:
                    tool_calls[idx]["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    tool_calls[idx]["arguments"] += tc.function.arguments
    t2 = time.perf_counter()
    ttft = (t1 - t0) if t1 else (t2 - t0)
    gen_s = max(t2 - (t1 or t0), 1e-6)
    toks = usage.completion_tokens if usage else 0
    return {
        "wall_s": round(t2 - t0, 2),
        "ttft_ms": round(ttft * 1000, 0),
        "tokens": toks,
        "decode_tps": round(toks / gen_s, 1),
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": list(tool_calls.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    args = ap.parse_args()

    c = OpenAI(base_url=args.base_url, api_key="local")
    model = "qwen4-35b-abliterated"

    # Warmup
    c.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Say OK"}],
        max_tokens=8,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    # 1. Fast coding (no thinking, 512 tokens)
    r_fast = run_stream(
        c, model,
        [{"role": "user", "content": "Write a complete Python asyncio token-bucket rate limiter class with burst support and unit tests."}],
        max_tokens=512,
        temp=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    # 2. Hard algorithmic coding (thinking = high)
    r_hard = run_stream(
        c, model,
        [
            {"role": "system", "content": "Return a single ```python``` code block containing the solution and assertions."},
            {"role": "user", "content": (
                "Implement a Python function `min_window_subseq(s: str, t: str) -> str` that finds the minimum contiguous substring "
                "of `s` such that `t` is a subsequence of it (return '' if none, earliest start on tie) in O(|s|*|t|) time. "
                "Include assertions for: ('abcdebdde','bde')->'bcde', ('jmeqksfrsdcmsiwvaovztaqenprpvnbstl','u')->'', "
                "('fgrqsqsnodwmxzkzxwqegkndaa','kzed')->'kzxwqegknd', and ('aaaa','aa')->'aa'."
            )},
        ],
        max_tokens=3072,
        temp=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"}},
    )
    code_ok = False
    try:
        txt = r_hard["content"]
        code = txt.split("```python")[1].split("```")[0] if "```python" in txt else txt
        exec(code, {})
        code_ok = True
    except Exception as e:
        code_ok = f"FAIL: {e}"

    # 3. Tool JSON test
    tools = [{
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search code in repository",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "glob": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    }]
    r_tool = run_stream(
        c, model,
        [{"role": "user", "content": "Search for 'router_logits' in all .py files, max 10 results."}],
        max_tokens=256,
        temp=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        tools=tools,
    )
    tool_ok = any(
        tc["name"] == "search_code" and "router_logits" in tc["arguments"]
        for tc in r_tool["tool_calls"]
    )

    summary = {
        "label": args.label,
        "fast_no_think": {
            "decode_tps": r_fast["decode_tps"],
            "ttft_ms": r_fast["ttft_ms"],
            "tokens": r_fast["tokens"],
            "wall_s": r_fast["wall_s"],
        },
        "hard_think_high": {
            "wall_s": r_hard["wall_s"],
            "tokens": r_hard["tokens"],
            "decode_tps": r_hard["decode_tps"],
            "code_ok": code_ok,
        },
        "tool_json_ok": tool_ok,
    }
    print(json.dumps(summary, indent=2))
    with open(f"bench_experts_{args.label}.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
