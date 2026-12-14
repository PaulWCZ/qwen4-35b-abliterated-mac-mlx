# Benchmarks & Reproduction Guide

All measurements below were recorded on a **MacBook Pro M4 Pro (64GB Unified Memory, 273 GB/s bandwidth, 20 GPU cores)** running **macOS 27.2.1** and **Splash 1.8.1** with **RadixArk DFlash2** (`--kv-format int8 --activations bf16 --max-memory 46G --max-context 128K`).

---

## 1. Head-to-Head Model Comparison (`scripts.bench compare`)

Command:
```bash
.venv/bin/python -m scripts.bench compare --label <name>
```

| Model | Short Code Peak (`temp=0`) | Short Code Avg | Avg TTFT | Thinking Decode (`min_window_subseq`) | Hard Algo Exec | Tool JSON | Abliterated |
|---|---:|---:|---:|---:|---|---|---|
| **`normal` (`ukisai` Swift 4-bit)** | **247.5 tok/s** | **192.6 tok/s** | **74 ms** | **224.5 tok/s** (4,096 tok, 18.56s) | **PASS** | **PASS** | No |
| **`heretic` (`CreeJee` Swift-Heretic 4-bit)** | **219.0 tok/s** | 149.9 tok/s | 79 ms | 148.8 tok/s (1,733 tok, **11.98s**) | FAIL (1 assert) | **PASS** | **Yes** |
| *Legacy Base Abliterated (`oQ4e`)* | 203.8 tok/s | 159.9 tok/s | 76 ms | 157.6 tok/s (1,880 tok, 12.27s) | FAIL (1 assert) | **PASS** | Yes |

Raw logs:
- [`benchmarks/compare_swift_official_4bit.json`](../benchmarks/compare_swift_official_4bit.json)
- [`benchmarks/compare_swift_heretic_4bit.json`](../benchmarks/compare_swift_heretic_4bit.json)
- [`benchmarks/compare_base_abliterated_oq4e.json`](../benchmarks/compare_base_abliterated_oq4e.json)

---

## 2. Long-Context & Prefix-Cache Suite (`scripts.bench suite`)

Command:
```bash
.venv/bin/python -m scripts.bench suite --salt my_salt --out suite_my_run.json
```

Same hardware & checkpoint (`oQ4e`), comparing **oMLX (MLX + Native MTP)** vs **Splash 1.8.1 (C++/Metal 4 + RadixArk DFlash2)**:

| Metric | oMLX (MLX + MTP) | **Splash 1.8.1 + DFlash2** | Speedup |
|---|---:|---:|---|
| Short Code Sustained (1,024 tok) | 89.7 tok/s | **172.5 tok/s** | **1.92×** |
| Medium Context (5.6K decode) | 74.4 tok/s | **151.0 tok/s** | **2.03×** |
| Long Context (22.1K cold decode) | 57.5 tok/s | **170.8 tok/s** | **2.97×** |
| Long Context (22.1K warm Prefix Cache) | 2.37s (12.0×) | **0.114s (211.8× · 193,197 tok/s)** | **20.8× faster TTFT** |
| OpenAI Tool Calling (`run_pytest`) | 0.687s (PASS) | **0.400s (PASS)** | **-42% latency** |
| Free RAM (on 64GB host) | 9.4 GB | **15.4 GB** | **+6 GB free** |

Raw log: [`benchmarks/benchmark_splash181_dflash2.json`](../benchmarks/benchmark_splash181_dflash2.json)

---

## 3. Parallel Throughput: 1 vs 2 vs 4 Concurrent Requests (`scripts.bench concurrent`)

Command:
```bash
.venv/bin/python -m scripts.bench concurrent --levels 1 2 4 --out concurrent_swift.json
```

### Text / Code Generation (`256 max_tokens` per request, `Swift Normal`)

| Concurrency | Wall Time | Total Tokens | Aggregate Throughput | Per-Stream Throughput |
|---:|---:|---:|---:|---:|
| `1` | 1.29s | 256 | 198.0 tok/s | 198.1 tok/s |
| `2` | 2.36s | 512 | **216.7 tok/s (+9%)** | 124.1 tok/s |
| `4` | 4.39s | 1,024 | **233.3 tok/s (+18%)** | 67.4 tok/s |

### Vision Image Classification (1600×900 PNG → structured JSON, `Swift Normal`)

| Concurrency | Wall Time | Throughput | Gain vs Sequential |
|---:|---:|---:|---|
| `1` | 3.68s (1 img) | 978 img/hour | baseline |
| **`2` (Sweet Spot)** | **4.37s (2 imgs)** | **1,649 img/hour** | **+69%** (`2.18s`/img) |
| `4` | 8.53s (4 imgs) | 1,689 img/hour | +73% (vision encoder saturates above 2–3) |

---

## 4. KV Cache & PLE Tuning Notes (M4 Pro 64GB)

We also benchmarked `--kv-format nvfp4 --ple-memory 4G` against `--kv-format int8 --ple-memory auto`:
- On **M4 Pro** (no native FP4 tensor ops), `int8` KV outperformed `nvfp4` by **+15%** at 5.6K context (`151.0` vs `130.7 tok/s`) and **+49%** at 22K context (`170.8` vs `114.8 tok/s`).
- `config/models.sh` therefore defaults to **`int8` KV + `auto` PLE + `46G` Metal budget**, keeping **~15.4 GB RAM free** for other desktop apps.
