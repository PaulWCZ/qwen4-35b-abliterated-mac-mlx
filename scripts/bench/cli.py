"""Unified CLI for reproducing all benchmarks: suite | compare | concurrent."""
from __future__ import annotations

import argparse
from pathlib import Path

from .client import DEFAULT_BASE_URL
from .compare import run_compare
from .concurrent import DEFAULT_IMAGE, run_concurrent
from .suite import run_suite


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.bench",
        description="Reproducible benchmark suite for Swift Qwen4-35B-A3B + Splash on Apple Silicon.",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible API base URL")
    parser.add_argument("--model", default=None, help="Explicit model ID (auto-detected if omitted)")

    sub = parser.add_subparsers(dest="command", required=True)

    p_suite = sub.add_parser("suite", help="Run throughput, long-context, prefix-cache & tool-calling suite")
    p_suite.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    p_suite.add_argument("--salt", default="run1", help="Prompt salt for cold prefill runs")
    p_suite.add_argument("--out", default=None, help="Optional output filename under benchmarks/")

    p_cmp = sub.add_parser("compare", help="Run head-to-head model comparison (peak, thinking algo, tool JSON, abliteration)")
    p_cmp.add_argument("--label", required=True, help="Label for output JSON (benchmarks/compare_<label>.json)")
    p_cmp.add_argument("--no-save", action="store_true", help="Print results without saving to benchmarks/")

    p_conc = sub.add_parser("concurrent", help="Run 1 vs 2 vs 4 parallel text & Vision image-classification benchmark")
    p_conc.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4], help="Concurrency levels to test")
    p_conc.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Image file for Vision concurrency test")
    p_conc.add_argument("--out", default=None, help="Optional output filename under benchmarks/")

    args = parser.parse_args()

    if args.command == "suite":
        run_suite(
            base_url=args.base_url,
            model=args.model,
            no_thinking=not args.thinking,
            salt=args.salt,
            out_file=args.out,
        )
    elif args.command == "compare":
        run_compare(
            label=args.label,
            base_url=args.base_url,
            model=args.model,
            save=not args.no_save,
        )
    elif args.command == "concurrent":
        run_concurrent(
            base_url=args.base_url,
            model=args.model,
            levels=args.levels,
            image_path=args.image,
            out_file=args.out,
        )
