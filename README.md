# Qwen4-35B-A3B Abliterated on Apple Silicon (M4 Pro 64GB)

Optimized local inference setup and R&D benchmark suite for running **Qwen4-35B-A3B Abliterated** (text + native vision + tool calling) on **Apple Silicon (M4 Pro 64GB Unified Memory)** using **MLX / oMLX**, **Native MTP**, **Resident PLE**, **Affine8 KV Cache**, **Tiered RAM+SSD Prefix Caching**, and the **EMNLP 2026 "Watch Your Norms" Eq. 4 MoE Router Hook (`k=8 → 16`)**.

![Qwen4-35B-A3B k=8 to 16 Eq.4 Benchmark on Apple M4 Pro 64GB](assets/benchmark_m4pro_eq4.png)

---

## Highlights

- **-27.0% end-to-end wall-clock time** on hard algorithmic coding (`26.81s → 19.57s`, Thinking High) with **zero retraining** by doubling active MoE experts (`k=8 → 16`) using per-token Eq. 4 norm rescaling.
- **-30.0% fewer thinking tokens** (`2,504 → 1,752`) — eliminates reasoning loops while maintaining **100% pass rate** on executed Python assertions and OpenAI Tool JSON calls.
- **87–92 tok/s sustained** on a laptop (`273 GB/s` M4 Pro) with **79.7% native MTP acceptance** (`2.25–2.65 tok/cycle`).
- **12× faster multi-turn coding agents** (`25.7s → 2.0–2.3s` TTFT on a ~22K-token repo context) via **4GB Hot RAM + 40GB SSD Write-Through Prefix Caching**.
- **Native Multimodal (Vision)** support + **OpenAI (`/v1`) & Anthropic (`/v1/messages`) APIs** out of the box — works directly with Cursor, Cline, Roo Code, Continue, and Claude Code.

---

## Benchmarks (MacBook Pro M4 Pro 64GB · macOS 15.2)

### 1. MoE Active Expert Scaling (`k=8` Stock vs `Eq. 4` Hook)

Measured with `scripts/run_expert_sweep.sh` (fresh RAM state per run, `temperature=0`, Resident PLE, Affine8 KV, Native MTP):

| Configuration | Short Code (`no-think`, 512 tok) | Hard Algo (`thinking=high`) Wall Time | Output Tokens | Sustained Decode | Code Exec & Tool JSON |
|---|---:|---:|---:|---:|---|
| **`k=8` (Stock)** | 84.0 tok/s (6.35s) | 26.81s | 2,504 | 94.8 tok/s | PASS / PASS |
| **`k=6 + Eq. 4`** | 79.8 tok/s (6.60s) | 22.26s | 2,014 | 92.0 tok/s | PASS / PASS |
| **`k=16 + Eq. 4` (Default)** | **87.3 tok/s (6.14s)** | **19.57s (-27.0%)** | **1,752 (-30.0%)** | **91.8 tok/s** | **PASS / PASS** |

### 2. Engine & Memory Optimization Ladder

Measured with `scripts/benchmark_qwen4.py`:

| Config | Short Code (1,024 tok) | 5-Prompt Peak (`temp=0`) | Short TTFT | 5.5K Ctx Decode | 21.8K Warm Decode | 21.8K Prefix Cache TTFT | Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A**: PLE mmap, BF16 KV, MTP | 73.4 tok/s | — | 544 ms | 33.6 tok/s | 81.1 tok/s | 2.38s (11.4×) | 12.3 GB |
| **C**: PLE mmap, Affine8 KV, MTP | 88.9 tok/s | — | 123 ms | 68.1 tok/s | **78.0 tok/s** | 2.35s (11.9×) | **12.0 GB** |
| **E**: Resident PLE, Affine8 KV, DFlash2 | **100.4 tok/s** | **104.1 tok/s** (avg 94.6) | 175–203 ms | 53.7 tok/s | 54.8 tok/s | **2.04s (12.6×)** | 9.1 GB |
| **F (Default)**: Resident PLE, Affine8 KV, Native MTP | 89.7 tok/s | 101.2 tok/s (avg **97.0**) | **86–126 ms** | **74.4 tok/s** | 72.2 tok/s | 2.37s (12.0×) | 9.4 GB |

> Raw JSON benchmark logs for every run are archived in [`benchmarks/`](benchmarks/).

---

## How the 3-Line Eq. 4 MLX Hook Works

Based on *Ebing & Glavaš, "Watch Your Norms" (EMNLP 2026)* applied in reverse (`k=8 → 16`), rescaling routed expert probabilities by the original `top_8` probability mass preserves the residual stream norm while unlocking twice as many specialized experts per token:

```python
p = mx.softmax(self.gate(x), axis=-1, precise=True)
inds = mx.argpartition(p, kth=-k, axis=-1)[..., -k:]
scores = mx.take_along_axis(p, inds, axis=-1)

# Eq. 4 per-token rescale: renorm(top_k(p)) * (top_k(p).sum() / top_8(p).sum())
inds_train = mx.argpartition(p, kth=-8, axis=-1)[..., -8:]
top_8_sum = mx.take_along_axis(p, inds_train, axis=-1).sum(axis=-1, keepdims=True)
scores = scores / top_8_sum  # shared_expert stays untouched
```

Controlled dynamically via the `QWEN4_EXPERTS` environment variable (`16` by default in `start_server.sh`, set `QWEN4_EXPERTS=8` for untouched stock fused kernels).

---

## Quickstart

### Prerequisites
- Apple Silicon Mac with **64GB+ Unified Memory** (tested on M4 Pro 64GB, macOS 15.2 Sequoia)
- [`uv`](https://docs.astral.sh/uv/) and Python 3.13
- ~40 GB free disk space (~33.3 GB model + SSD prefix cache)

### 1. Clone & Run Automated Setup

```bash
git clone https://github.com/PaulWCZ/qwen4-35b-abliterated-mac-mlx.git
cd qwen4-35b-abliterated-mac-mlx
./scripts/setup.sh
```

This installs the Python 3.13 environment, the prebuilt `oMLX v0.8.6rc1` macOS 15 wheel (with custom Metal kernels — no full Xcode required), applies the idempotent `Eq. 4` MoE router hook, and downloads [`Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP`](https://huggingface.co/Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP).

### 2. Start the Local Server

```bash
./start_server.sh
```

- **OpenAI API**: `http://127.0.0.1:8088/v1`
- **Anthropic API**: `http://127.0.0.1:8088/v1/messages`
- **Web Admin UI**: `http://127.0.0.1:8088`
- **Model ID**: `qwen4-35b-abliterated`

Override defaults anytime:

```bash
PORT=8090 QWEN4_EXPERTS=8 ./start_server.sh   # Stock k=8 on custom port
```

---

## IDE & Coding Agent Integration

### Cursor / Cline / Roo Code / Continue (OpenAI-Compatible)
- **Provider**: `OpenAI Compatible`
- **Base URL**: `http://127.0.0.1:8088/v1`
- **API Key**: `local`
- **Model**: `qwen4-35b-abliterated`

### Claude Code (Native Anthropic Endpoint)
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8088 \
ANTHROPIC_AUTH_TOKEN=local \
claude --model qwen4-35b-abliterated
```

### Python SDK (Thinking Effort & Vision)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local")

resp = client.chat.completions.create(
    model="qwen4-35b-abliterated",
    messages=[{"role": "user", "content": "Implement a lock-free ring buffer in Rust."}],
    # Options: enable_thinking=False for max speed, or reasoning_effort="low"|"medium"|"high"
    extra_body={"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"}},
)
print(resp.choices[0].message.content)
```

---

## Repository Structure

```text
├── assets/
│   └── benchmark_m4pro_eq4.png     # 16:9 benchmark infographic
├── benchmarks/                     # Raw JSON benchmark outputs (Configs A–F & k=6..16)
├── omlx_data/
│   └── model_settings.json         # Tuned oMLX config (Resident PLE, Affine8 KV, MTP)
├── scripts/
│   ├── setup.sh                    # 1-command full installation & model download
│   ├── apply_eq4_patch.py          # Idempotent Eq. 4 MoE router hook installer
│   ├── bench_experts.py            # Eq. 4 active-expert benchmark (no-think + think + tool JSON)
│   ├── benchmark_qwen4.py          # Throughput, long-context & prefix-cache benchmark suite
│   ├── run_expert_sweep.sh         # Automated k=8, 6, 12, 16 sweep runner
│   └── generate_x_visual.py        # Infographic generator
├── pyproject.toml
├── start_server.sh                 # Optimized server launcher (QWEN4_EXPERTS=16 default)
└── LICENSE
```

---

## Tips & Notes

- **Idle Memory / macOS Swap**: If you leave the server idle for days, macOS may compress or swap inactive GPU/RAM pages to SSD, temporarily lowering tok/s until reloaded. Either stop the server when not coding (`~3–4s` cold reload) or add `"ttl_seconds": 1800` to `omlx_data/model_settings.json` for automatic unloading.
- **macOS 26.4 (Tahoe) Upgrade Path**: On macOS 26.4+, you can also install [Splash](https://github.com/incoai/splash) (`brew install incoai/tap/splash`) and wire it behind `oMLX` (`external_engine: "splash"`) for C++/Metal 4 kernels + DFlash2 `block=8`.

## License

MIT — see [LICENSE](LICENSE).
