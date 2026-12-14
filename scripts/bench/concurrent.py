"""Concurrency benchmark: 1 vs 2 vs 4 parallel text/code and Vision image-classification requests."""
from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from .client import DEFAULT_API_KEY, make_client, resolve_model, save_json

DEFAULT_IMAGE = Path(__file__).resolve().parent.parent.parent / "assets" / "benchmark_splash_m4pro.png"

TEXT_PROMPTS = [
    "Write a Python binary search function with type hints and 3 unit tests.",
    "Write a TypeScript debounce function with cancel support and example usage.",
    "Write a Rust function to reverse a singly linked list with tests.",
    "Write a Python asyncio token-bucket rate limiter class with burst support.",
]


async def _one_text(client: AsyncOpenAI, model: str, prompt: str) -> tuple[int, float]:
    t0 = time.perf_counter()
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return resp.usage.completion_tokens, time.perf_counter() - t0


async def _one_vision(client: AsyncOpenAI, model: str, img_b64: str, idx: int) -> tuple[int, float]:
    t0 = time.perf_counter()
    resp = await client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": f"[item #{idx}] Classify this image into JSON with keys: category, primary_color, main_metric, summary."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ],
        }],
        max_tokens=160,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return resp.usage.completion_tokens, time.perf_counter() - t0


async def _run_async(base_url: str, model_id: str, levels: list[int], image_path: Path) -> dict[str, Any]:
    client = AsyncOpenAI(base_url=base_url, api_key=DEFAULT_API_KEY)
    await _one_text(client, model_id, "Say OK")

    text_results = []
    print("=== [A] Code / Text Concurrency (256 max_tokens each) ===")
    for n in levels:
        t0 = time.perf_counter()
        res = await asyncio.gather(*[_one_text(client, model_id, TEXT_PROMPTS[i % len(TEXT_PROMPTS)]) for i in range(n)])
        wall = time.perf_counter() - t0
        tot_tok = sum(x[0] for x in res)
        entry = {
            "concurrency": n,
            "wall_s": round(wall, 2),
            "total_tokens": tot_tok,
            "aggregate_tps": round(tot_tok / wall, 1),
            "per_stream_tps": round((tot_tok / n) / (sum(x[1] for x in res) / n), 1),
        }
        text_results.append(entry)
        print(f"  n={n} | wall={entry['wall_s']:5.2f}s | AGG={entry['aggregate_tps']:6.1f} tok/s | per-stream={entry['per_stream_tps']:5.1f} tok/s")

    vision_results = []
    if image_path.is_file():
        img_b64 = base64.b64encode(image_path.read_bytes()).decode()
        print("\n=== [B] Vision Image Classification Concurrency (PNG -> JSON) ===")
        for n in levels:
            t0 = time.perf_counter()
            res = await asyncio.gather(*[_one_vision(client, model_id, img_b64, i + 100 * n) for i in range(n)])
            wall = time.perf_counter() - t0
            tot_tok = sum(x[0] for x in res)
            entry = {
                "concurrency": n,
                "wall_s": round(wall, 2),
                "images_per_hour": round((n / wall) * 3600),
                "aggregate_tps": round(tot_tok / wall, 1),
            }
            vision_results.append(entry)
            print(f"  n={n} | wall={entry['wall_s']:5.2f}s | {entry['images_per_hour']:5d} img/h | AGG={entry['aggregate_tps']:5.1f} tok/s")

    return {"model": model_id, "text": text_results, "vision": vision_results}


def run_concurrent(
    *,
    base_url: str,
    model: str | None = None,
    levels: list[int] | None = None,
    image_path: Path = DEFAULT_IMAGE,
    out_file: str | None = None,
) -> dict[str, Any]:
    sync_client = make_client(base_url)
    model_id = resolve_model(sync_client, model)
    results = asyncio.run(_run_async(base_url, model_id, levels or [1, 2, 4], image_path))
    if out_file:
        path = save_json(results, out_file)
        print(f"\nSaved results to {path}")
    else:
        print("\n" + json.dumps(results, indent=2))
    return results
