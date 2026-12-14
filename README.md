# Qwen4-35B-A3B Abliterated at 206 tok/s on Apple Silicon (M4 Pro 64GB)

Minimal, single-command local inference setup for running **Qwen4-35B-A3B Abliterated** (text + native vision + tool calling) on **Apple Silicon (M4 Pro 64GB)** using **[Splash 1.8.1](https://github.com/incoai/splash)** (C++/Metal 4) + **RadixArk DFlash2** speculative decoding.

![Splash 1.8.1 + DFlash2 206 tok/s Benchmark on Apple M4 Pro 64GB](assets/benchmark_splash_m4pro.png)

---

## Highlights

- **206.3 tok/s peak · 163.5 tok/s avg** on short coding prompts (`62–122 ms` TTFT, `temp=0`).
- **172.5 tok/s sustained** over 1,024 tokens — and **170.8 tok/s even at 22K context**.
- **114 ms TTFT on 22K-token Prefix Cache hits** (**211.8× speedup**, `193,197 tok/s` effective prefill) with persistent SSD KV caching.
- **15.4 GB free RAM** on a 64GB MacBook Pro (`~24.3 GB` active Metal allocation).
- **Native Multimodal (Vision + PDF)** & **OpenAI-compatible API (`/v1`)** + built-in Web UI — works out of the box with Cursor, Cline, Roo Code, Continue, and custom Python scripts.

---

## Benchmarks (MacBook Pro M4 Pro 64GB · macOS 27.2.1)

Same hardware (`273 GB/s` M4 Pro, 64GB), same checkpoint (`Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP`):

| Metric | oMLX (MLX + Native MTP) | **Splash 1.8.1 + DFlash2** | Speedup |
|---|---:|---:|---|
| **Short Code Peak / Avg (5 prompts)** | 101.2 / 97.0 tok/s | **206.3 / 163.5 tok/s** | **2.0× peak / +69% avg** |
| **Sustained Code (1,024 tokens)** | 89.7 tok/s | **172.5 tok/s** | **1.92×** |
| **Medium Context (5.6K decode)** | 74.4 tok/s | **151.0 tok/s** | **2.03×** |
| **Long Context (22.1K cold decode)** | 57.5 tok/s | **170.8 tok/s** | **2.97×** |
| **Long Context (22.1K warm Prefix Cache)** | 2.37s (12.0×) | **0.114s (211.8×)** | **20.8× faster TTFT** |
| **OpenAI Tool Calling (`run_pytest`)** | 0.687s (PASS) | **0.400s (PASS)** | **-42% latency** |
| **Vision (PNG image QA)** | 2.69s (PASS) | **3.31s (PASS)** | Native |
| **Free RAM (on 64GB)** | 9.4 GB | **15.4 GB** | **+6 GB free** |

> Raw benchmark JSON: [`benchmarks/benchmark_splash181_dflash2.json`](benchmarks/benchmark_splash181_dflash2.json)

---

## Quickstart

### Prerequisites
- Apple Silicon Mac with **64GB+ Unified Memory** (tested on M4 Pro 64GB)
- **macOS 26.4 (Tahoe) or newer** (tested on macOS 27.2.1)
- [Homebrew](https://brew.sh/) & [`uv`](https://docs.astral.sh/uv/)

### 1. Install & Download Models (One Command)

```bash
git clone https://github.com/PaulWCZ/qwen4-35b-abliterated-mac-mlx.git
cd qwen4-35b-abliterated-mac-mlx
./scripts/setup.sh
```

Installs `splash` via Homebrew and downloads:
- Target model: [`Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP`](https://huggingface.co/Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP) (~33 GB)
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (0.74 GB)

### 2. Start the Server (One Command)

```bash
./start.sh
```

- **OpenAI API**: `http://127.0.0.1:8088/v1`
- **Web UI**: `http://127.0.0.1:8088`
- **Status / Telemetry**: `http://127.0.0.1:8088/status`
- **Model ID**: `qwen4-35b-abliterated`
- **Custom Port**: `PORT=8090 ./start.sh`

---

## IDE & Client Integration

### Cursor / Cline / Roo Code / Continue
- **Provider**: `OpenAI Compatible`
- **Base URL**: `http://127.0.0.1:8088/v1`
- **API Key**: `local`
- **Model**: `qwen4-35b-abliterated`

### Python SDK (Text, Thinking & Vision)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local")

resp = client.chat.completions.create(
    model="qwen4-35b-abliterated",
    messages=[{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
```

---

## Repository Structure

```text
├── assets/
│   └── benchmark_splash_m4pro.png         # 16:9 benchmark infographic
├── benchmarks/
│   └── benchmark_splash181_dflash2.json   # Raw Splash 1.8.1 + DFlash2 benchmark log
├── scripts/
│   ├── setup.sh                           # 1-command install (Splash + model + DFlash2)
│   └── benchmark_qwen4.py                 # Reproducible benchmark suite
├── pyproject.toml
├── start.sh                               # Single-command launcher
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE).
