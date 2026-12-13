#!/usr/bin/env python3
"""
Apply the EMNLP 2026 "Watch Your Norms" Eq. 4 MoE active-expert hook (QWEN4_EXPERTS)
to mlx-vlm and oMLX inside the project's .venv. Idempotent.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SITE = next((ROOT / ".venv/lib").glob("python3.*/site-packages"))


def patch_file(rel_path: str, marker: str, target: str, replacement: str):
    p = SITE / rel_path
    txt = p.read_text()
    if marker in txt:
        print(f"[skip] already patched: {rel_path}")
        return
    if target not in txt:
        print(f"[warn] target not found in {rel_path}", file=sys.stderr)
        sys.exit(1)
    p.write_text(txt.replace(target, replacement, 1))
    print(f"[ok]   patched: {rel_path}")


def main():
    patch_file(
        "mlx_vlm/models/qwen3_5_moe/language.py",
        "QWEN4_EXPERTS",
        """    def __call__(self, x: mx.array) -> mx.array:
        gates = self.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)

        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)""",
        """    def __call__(self, x: mx.array) -> mx.array:
        import os
        gates = self.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)

        k_train = self.top_k
        env_k = os.environ.get("QWEN4_EXPERTS")
        k = int(env_k) if env_k else k_train

        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if k != k_train:
            inds_train = mx.argpartition(gates, kth=-k_train, axis=-1)[..., -k_train:]
            top_train_sum = mx.take_along_axis(gates, inds_train, axis=-1).sum(
                axis=-1, keepdims=True
            )
            scores = scores / top_train_sum
        elif self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)""",
    )

    patch_file(
        "omlx/patches/qwen35_moe_router.py",
        "QWEN4_EXPERTS",
        """        def vlm_patched_call(self, x):
            if not router_eligible(x, self.num_experts):
                return vlm_orig(self, x)""",
        """        def vlm_patched_call(self, x):
            import os
            env_k = os.environ.get("QWEN4_EXPERTS")
            if (env_k and int(env_k) != self.top_k) or not router_eligible(x, self.num_experts):
                return vlm_orig(self, x)""",
    )

    patch_file(
        "omlx/patches/qwen35_moe_routed_decode.py",
        "env_k = os.environ.get(\"QWEN4_EXPERTS\")",
        """    global _WINDOW_DISABLED, _WINDOW_PROVEN
    if (""",
        """    global _WINDOW_DISABLED, _WINDOW_PROVEN
    import os
    env_k = os.environ.get("QWEN4_EXPERTS")
    if env_k and int(env_k) != block.top_k:
        return None
    if (""",
    )

    patch_file(
        "omlx/patches/qwen35_moe_routed_decode.py",
        "if env_k and int(env_k) != self.top_k:",
        """    def patched_call(self, x):
        global _DISABLED, _PROVEN""",
        """    def patched_call(self, x):
        import os
        env_k = os.environ.get("QWEN4_EXPERTS")
        if env_k and int(env_k) != self.top_k:
            return orig_call(self, x)
        global _DISABLED, _PROVEN""",
    )
    print("\nDone! Launch with: QWEN4_EXPERTS=16 ./start_server.sh")


if __name__ == "__main__":
    main()
