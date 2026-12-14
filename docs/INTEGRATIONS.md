# IDE, Agent & Python Integrations

All recipes assume the server is running via `./start.sh` on `http://127.0.0.1:8088/v1`.

- **`normal` model ID**: `qwen4-35b-swift`
- **`heretic` model ID**: `qwen4-35b-abliterated`

---

## 1. Cursor / Cline / Roo Code / Continue

- **Provider**: `OpenAI Compatible`
- **Base URL**: `http://127.0.0.1:8088/v1`
- **API Key**: `local` *(any non-empty string)*
- **Model**: `qwen4-35b-swift` *(or `qwen4-35b-abliterated`)*

---

## 2. Python SDK — Text & Thinking Control

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local")

resp = client.chat.completions.create(
    model="qwen4-35b-swift",
    messages=[{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    # Set enable_thinking=False for fastest direct responses (200-247 tok/s)
    # Set enable_thinking=True for complex coding/reasoning (224 tok/s sustained)
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)
print(resp.choices[0].message.content)
```

---

## 3. High-Throughput Async Vision Classification (`1,650+ img/hour`)

On Apple M4 Pro, running **`concurrency=2`** saturates the Vision encoder cleanly and boosts image-classification throughput by **+69%** (`978 → 1,649 img/hour`) without hurting responsiveness:

```python
import asyncio
import base64
from pathlib import Path
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local")
sem = asyncio.Semaphore(2)  # Optimal M4 Pro Vision concurrency


async def classify_image(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode()
    async with sem:
        resp = await client.chat.completions.create(
            model="qwen4-35b-swift",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Classify this image into JSON with keys: category, tags, summary."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
            max_tokens=200,
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return resp.choices[0].message.content


async def main(paths: list[Path]) -> list[str]:
    return await asyncio.gather(*(classify_image(p) for p in paths))
```

---

## 4. Environment Overrides for `./start.sh`

All runtime settings are centralized in [`config/models.sh`](../config/models.sh) and can be overridden per launch:

```bash
PORT=8090 ./start.sh normal                 # Custom port
MAX_MEMORY=40G ./start.sh normal            # Leave more RAM for Docker / heavy apps
MAX_CONTEXT=256K ./start.sh normal          # Larger context ceiling
MODEL_NAME=my-alias ./start.sh heretic      # Custom served model alias
```
