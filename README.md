# Swift Qwen4-35B-A3B at 247 tok/s on Apple Silicon (M4 Pro 64GB)

Minimal, single-command local inference setup for running **Swift-Qwen4-35B-A3B** (**Normal** + **Heretic Abliterated**) with native vision and tool calling on **Apple Silicon (M4 Pro 64GB)** using **[Splash 1.8.1](https://github.com/incoai/splash)** (C++/Metal 4) + **RadixArk DFlash2** speculative decoding.

![Swift Qwen4-35B-A3B + Splash 1.8.1 + DFlash2 247 tok/s Benchmark on Apple M4 Pro 64GB](assets/benchmark_splash_m4pro.png)

---

## Highlights

- **247.5 tok/s peak · 192.6 tok/s avg** on short coding prompts (`74 ms` TTFT, `temp=0`) with **Swift-Qwen4 Official**.
- **224.5 tok/s sustained** in Thinking mode — solving hard algorithmic coding (`min_window_subseq`) with **100% assertion pass rate**.
- **219.0 tok/s peak** with **Swift-Qwen4 Heretic (Abliterated)** — zero refusals, 100% Tool Calling JSON pass.
- **114 ms TTFT on 22K-token Prefix Cache hits** (**211.8× speedup**) with persistent SSD KV caching.
- **15.4 GB free RAM** on a 64GB MacBook Pro (`--max-memory 46G`), leaving plenty of headroom for IDEs and browsers.
- **Single interactive `./start.sh`** — automatically prompts to launch `normal` or `heretic` (or pass `./start.sh normal` / `./start.sh heretic`).

---

## Benchmarks (MacBook Pro M4 Pro 64GB · macOS 27.2.1)

Measured on the same hardware (`273 GB/s` M4 Pro, 64GB) under **Splash 1.8.1 + RadixArk DFlash2** (`int8` KV, `bf16` activations, `temp=0`):

| Model | Short Code Peak | Short Code Avg | TTFT | Thinking Decode | Hard Algo Exec | Tool Calling | Abliterated |
|---|---:|---:|---:|---:|---|---|---|
| **`normal` (`ukisai` Swift 4-bit)** | **247.5 tok/s** | **192.6 tok/s** | **74 ms** | **224.5 tok/s** | **PASS** | **PASS** | No (Official) |
| **`heretic` (`CreeJee` Swift-Heretic 4-bit)** | **219.0 tok/s** | 149.9 tok/s | 79 ms | 148.8 tok/s (11.98s) | FAIL (1 assert) | **PASS** | **Yes (Heretic)** |
| *Legacy Base Abliterated (`oQ4e`)* | 203.8 tok/s | 159.9 tok/s | 76 ms | 157.6 tok/s (12.27s) | FAIL (1 assert) | PASS | Yes |

### Splash 1.8.1 vs oMLX Speedup (Same Hardware & Contexts)

| Workload | oMLX (MLX + Native MTP) | **Splash 1.8.1 + DFlash2** | Speedup |
|---|---:|---:|---|
| Short Code Peak (5 prompts) | 101.2 tok/s | **206.3–247.5 tok/s** | **2.0× – 2.4×** |
| Medium Context (5.6K decode) | 74.4 tok/s | **151.0 tok/s** | **2.03×** |
| Long Context (22.1K cold decode) | 57.5 tok/s | **170.8 tok/s** | **2.97×** |
| Long Context (22.1K warm Prefix Cache) | 2.37s (12.0×) | **0.114s (211.8×)** | **20.8× faster TTFT** |
| Free RAM (on 64GB) | 9.4 GB | **15.4 GB** | **+6 GB free** |

> Raw JSON benchmark logs are archived in [`benchmarks/`](benchmarks/).

---

## Quickstart

### Prerequisites
- Apple Silicon Mac with **64GB+ Unified Memory** (tested on M4 Pro 64GB)
- **macOS 26.4 (Tahoe) or newer** (tested on macOS 27.2.1)
- [Homebrew](https://brew.sh/) & [`uv`](https://docs.astral.sh/uv/)

### 1. Install & Download Models

```bash
git clone https://github.com/PaulWCZ/qwen4-35b-abliterated-mac-mlx.git
cd qwen4-35b-abliterated-mac-mlx
./scripts/setup.sh          # Downloads both normal + heretic (or pass: normal | heretic)
```

Installs `splash` via Homebrew, downloads `RadixArk/Qwen4-35B-A3B-Dflash2` (0.74 GB), and downloads:
- **`normal`**: [`ukisai/Swift-Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit) (~32.4 GB, auto-converted to Splash BF16 scales + conv1d layout)
- **`heretic`**: [`CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-MLX-Splash-4bit`](https://huggingface.co/CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-MLX-Splash-4bit) (~32.9 GB, Splash-ready)

### 2. Start the Server (One Command)

```bash
./start.sh                  # Interactive prompt: 1) normal  2) heretic
./start.sh normal           # Launch Swift Official directly (247 tok/s peak)
./start.sh heretic          # Launch Swift Heretic Abliterated directly (219 tok/s peak)
```

- **OpenAI API**: `http://127.0.0.1:8088/v1`
- **Web UI**: `http://127.0.0.1:8088`
- **Status / Telemetry**: `http://127.0.0.1:8088/status`
- **Model ID**: `qwen4-35b-swift` (`normal`) or `qwen4-35b-abliterated` (`heretic`)
- **Custom Port**: `PORT=8090 ./start.sh normal`

---

## IDE & Client Integration

### Cursor / Cline / Roo Code / Continue
- **Provider**: `OpenAI Compatible`
- **Base URL**: `http://127.0.0.1:8088/v1`
- **API Key**: `local`
- **Model**: `qwen4-35b-swift` (or `qwen4-35b-abliterated` for Heretic)

### Python SDK (Text, Thinking & Vision)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local")

resp = client.chat.completions.create(
    model="qwen4-35b-swift",
    messages=[{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)
print(resp.choices[0].message.content)
```

---

## Repository Structure

```text
├── assets/
│   └── benchmark_splash_m4pro.png         # 16:9 benchmark infographic
├── benchmarks/                            # Raw JSON benchmark outputs
├── scripts/
│   ├── setup.sh                           # 1-command install (Splash + DFlash2 + Swift models)
│   ├── compare_models.py                  # Head-to-head model benchmark (speed, thinking, tool JSON)
│   └── benchmark_qwen4.py                 # Long-context & prefix-cache benchmark suite
├── pyproject.toml
├── start.sh                               # Interactive single-command launcher (normal / heretic)
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE).
