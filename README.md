# Swift Qwen4-35B-A3B on Apple Silicon (247 tok/s · M4 Pro 64GB)

Clean, single-command local inference setup and reproducible benchmark suite for running **Swift-Qwen4-35B-A3B** (**Normal** and **Heretic Abliterated**) with native Vision and Tool Calling on **Apple Silicon (M4 Pro 64GB)** using **[Splash 1.8.1](https://github.com/incoai/splash)** (C++/Metal 4) and **RadixArk DFlash2**.

![Swift Qwen4-35B-A3B + Splash 1.8.1 + DFlash2 Benchmark on Apple M4 Pro 64GB](assets/benchmark_splash_m4pro.png)

---

## Highlights

- **247.5 tok/s peak · 192.6 tok/s avg** on short coding prompts (`74 ms` TTFT, `temp=0`) with **Swift Normal**.
- **224.5 tok/s sustained** in Thinking mode — 100% pass rate on hard algorithmic coding (`min_window_subseq`).
- **219.0 tok/s peak** with **Swift Heretic (Abliterated)** — zero refusals, 100% Tool Calling JSON pass.
- **1,649+ images/hour** on Vision image classification at `concurrency=2` (**+69%** over sequential).
- **114 ms TTFT on 22K-token Prefix Cache hits** (**211.8× speedup**) with persistent SSD KV caching.
- **15.4 GB free RAM** on a 64GB MacBook Pro (`--max-memory 46G`), leaving comfortable headroom for IDEs and browsers.

---

## Quickstart

### Prerequisites
- Apple Silicon Mac with **64GB+ Unified Memory** (tested on M4 Pro 64GB, `273 GB/s`)
- **macOS 26.4 (Tahoe) or newer** (tested on macOS 27.2.1)
- [Homebrew](https://brew.sh/) & [`uv`](https://docs.astral.sh/uv/)

### 1. Install & Download Models

```bash
git clone https://github.com/PaulWCZ/qwen4-35b-abliterated-mac-mlx.git
cd qwen4-35b-abliterated-mac-mlx
./scripts/setup.sh            # Installs Splash + DFlash2 + both models (or pass: normal | heretic)
```

### 2. Launch the Local Server

```bash
./start.sh                    # Interactive prompt: 1) normal  2) heretic
./start.sh normal             # Launch Swift Official directly (247 tok/s peak)
./start.sh heretic            # Launch Swift Heretic Abliterated directly (219 tok/s peak)
```

- **OpenAI API**: `http://127.0.0.1:8088/v1`
- **Web UI**: `http://127.0.0.1:8088`
- **Live Telemetry**: `http://127.0.0.1:8088/status`
- **Overrides**: `PORT=8090 MAX_MEMORY=42G ./start.sh normal`

---

## Summary Results (M4 Pro 64GB · macOS 27.2.1)

| Model (Splash 1.8.1 + DFlash2) | Peak (`no-think`) | Avg (`no-think`) | Thinking Decode | Hard Algo Exec | Tool JSON | Abliterated |
|---|---:|---:|---:|---|---|---|
| **`normal` (`ukisai` Swift 4-bit)** | **247.5 tok/s** | **192.6 tok/s** | **224.5 tok/s** | **PASS** | **PASS** | No |
| **`heretic` (`CreeJee` Swift-Heretic 4-bit)** | **219.0 tok/s** | 149.9 tok/s | 148.8 tok/s (11.98s) | FAIL (1 assert) | **PASS** | **Yes** |

See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for full tables (long-context, prefix cache, concurrency 1/2/4, Splash vs oMLX) and exact reproduction commands.

---

## Replicate Benchmarks

Start the server (`./start.sh normal` or `./start.sh heretic`), then run any benchmark module via the unified CLI:

```bash
# 1. Peak code speed, hard thinking algo exec, tool JSON & abliteration check
.venv/bin/python -m scripts.bench compare --label my_run

# 2. Sustained throughput, 5.6K & 22K context, warm prefix-cache speedup & tool calling
.venv/bin/python -m scripts.bench suite --out suite_my_run.json

# 3. Parallel throughput (1 vs 2 vs 4 concurrent text & Vision PNG classification requests)
.venv/bin/python -m scripts.bench concurrent --out concurrent_my_run.json
```

---

## Documentation & Architecture

- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full benchmark methodology, results tables, and replication guide
- **[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)** — Cursor, Cline, Roo Code, Continue, Python SDK, and Async Vision (`Semaphore(2)`) recipes

```text
├── assets/
│   └── benchmark_splash_m4pro.png      # 16:9 benchmark visual
├── benchmarks/                         # Archived raw JSON benchmark outputs
├── config/
│   └── models.sh                       # Single source of truth for model IDs, paths & Splash flags
├── docs/
│   ├── BENCHMARKS.md                   # Detailed benchmarks & reproduction instructions
│   └── INTEGRATIONS.md                 # IDE, agent & high-throughput Python recipes
├── scripts/
│   ├── setup.sh                        # 1-command installer (Splash + DFlash2 + BF16/conv1d prep)
│   └── bench/                          # Modular, DRY benchmark CLI package
│       ├── cli.py                      # Unified CLI: suite | compare | concurrent
│       ├── client.py                   # Shared OpenAI streaming, timing & memory helpers
│       ├── compare.py                  # Head-to-head model comparison
│       ├── concurrent.py               # 1 vs 2 vs 4 text & Vision concurrency benchmark
│       └── suite.py                    # Long-context & prefix-cache benchmark suite
├── pyproject.toml
├── start.sh                            # Interactive single-command launcher
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE).
