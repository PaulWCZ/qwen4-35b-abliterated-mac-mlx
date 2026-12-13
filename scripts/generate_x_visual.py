#!/usr/bin/env python3
"""Generate a crisp 1600x900 X-ready infographic for Qwen4-35B-A3B k=8->16 Eq.4 on M4 Pro 64GB."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
img = Image.new("RGB", (W, H), "#0B0F17")
draw = ImageDraw.Draw(img)

# Subtle top-right & bottom-left glow accents
for r, alpha in [(420, 18), (300, 14), (180, 10)]:
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((W - 350 - r, -120 - r, W - 350 + r, -120 + r), fill=(16, 185, 129, alpha))
    od.ellipse((150 - r, H + 80 - r, 150 + r, H + 80 + r), fill=(59, 130, 246, alpha))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
draw = ImageDraw.Draw(img)

SF = "/System/Library/Fonts/SFNS.ttf"
SF_MONO = "/System/Library/Fonts/SFNSMono.ttf"
ARIAL_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

f_badge = ImageFont.truetype(SF_MONO, 18)
f_title = ImageFont.truetype(ARIAL_B, 42)
f_sub = ImageFont.truetype(SF, 21)
f_kpi_num = ImageFont.truetype(ARIAL_B, 52)
f_kpi_lbl = ImageFont.truetype(ARIAL_B, 20)
f_kpi_sub = ImageFont.truetype(SF, 17)
f_sec = ImageFont.truetype(ARIAL_B, 22)
f_bar_lbl = ImageFont.truetype(ARIAL_B, 19)
f_bar_val = ImageFont.truetype(SF_MONO, 18)
f_code = ImageFont.truetype(SF_MONO, 18)
f_foot = ImageFont.truetype(SF_MONO, 16)


def rrect(xy, radius=18, fill="#131A26", outline="#1F2A3C", width=2):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


# Top badge
rrect((60, 42, 468, 78), radius=18, fill="#0D2820", outline="#10B981", width=1)
draw.text((80, 50), "APPLE SILICON · ZERO RETRAINING", font=f_badge, fill="#34D399")

# Title & subtitle
draw.text((60, 96), "Doubling MoE Experts (k=8 → 16 + Eq. 4) on Mac M4 Pro", font=f_title, fill="#F8FAFC")
draw.text(
    (60, 152),
    "Qwen4-35B-A3B Abliterated (oQ4e-MTP) · oMLX · Resident PLE · Affine8 KV · Native MTP",
    font=f_sub,
    fill="#94A3B8",
)

# 3 Hero KPI Cards
kpis = [
    ("-27.0%", "Faster End-to-End", "26.81s → 19.57s (Hard Algo, Think High)", "#10B981", "#0D2820"),
    ("-30.0%", "Fewer Thinking Tokens", "2,504 → 1,752 tok · Zero Reasoning Loops", "#38BDF8", "#0C2233"),
    ("87–92 tok/s", "Sustained on Laptop", "87.3 no-think (+3.9%) · 91.8 think · 100% PASS", "#A78BFA", "#1B1530"),
]
card_w = 468
for i, (num, lbl, sub, accent, bg) in enumerate(kpis):
    x0 = 60 + i * (card_w + 38)
    rrect((x0, 206, x0 + card_w, 356), radius=20, fill=bg, outline=accent, width=2)
    draw.text((x0 + 28, 224), num, font=f_kpi_num, fill=accent)
    draw.text((x0 + 28, 290), lbl, font=f_kpi_lbl, fill="#F8FAFC")
    draw.text((x0 + 28, 319), sub, font=f_kpi_sub, fill="#CBD5E1")

# Left Panel: Bar Chart Comparison
rrect((60, 390, 940, 816), radius=20, fill="#111827", outline="#1F2937", width=2)
draw.text((92, 418), "Hard Algorithmic Coding (Thinking = High, Temp = 0)", font=f_sec, fill="#F8FAFC")
draw.text((92, 448), "Lower wall-clock time & fewer tokens = smarter, faster local dev", font=f_kpi_sub, fill="#94A3B8")

rows = [
    ("k=8  (Stock)", 26.81, 2504, 94.8, "#64748B", False),
    ("k=6  + Eq. 4", 22.26, 2014, 92.0, "#38BDF8", False),
    ("k=16 + Eq. 4", 19.57, 1752, 91.8, "#10B981", True),
]
max_s = 28.0
bar_x0 = 260
bar_max_w = 480

for idx, (label, wall_s, toks, tps, color, highlight) in enumerate(rows):
    y = 502 + idx * 96
    if highlight:
        rrect((82, y - 14, 918, y + 76), radius=14, fill="#0D231D", outline="#10B981", width=1)
    draw.text((96, y + 10), label, font=f_bar_lbl, fill="#FFFFFF" if highlight else "#CBD5E1")

    bw = int((wall_s / max_s) * bar_max_w)
    draw.rounded_rectangle((bar_x0, y + 6, bar_x0 + bw, y + 42), radius=10, fill=color)
    draw.text((bar_x0 + bw + 14, y + 12), f"{wall_s:.2f}s", font=f_bar_val, fill=color)
    draw.text(
        (bar_x0, y + 46),
        f"{toks:,} tokens  ·  {tps:.1f} tok/s  ·  Code & Tool JSON: PASS",
        font=f_foot,
        fill="#94A3B8" if not highlight else "#A7F3D0",
    )

# Right Panel: 3-Line MLX Hook + Stack Info
rrect((976, 390, 1540, 622), radius=20, fill="#111827", outline="#1F2937", width=2)
draw.text((1006, 418), "The 3-Line MLX Router Hook (Eq. 4)", font=f_sec, fill="#F8FAFC")
code_lines = [
    ("p = mx.softmax(gate(x), axis=-1)", "#E2E8F0"),
    ("top_r = take_top_k(p, k=16)", "#34D399"),
    ("top_8_sum = take_top_k(p, k=8).sum()", "#38BDF8"),
    ("scores = top_r / top_8_sum", "#FBBF24"),
    ("# shared_expert untouched", "#64748B"),
]
for i, (line, col) in enumerate(code_lines):
    draw.text((1006, 464 + i * 29), line, font=f_code, fill=col)

rrect((976, 646, 1540, 816), radius=20, fill="#111827", outline="#1F2937", width=2)
draw.text((1006, 672), "Full Local Stack (M4 Pro · 64GB RAM)", font=f_sec, fill="#F8FAFC")
stack_lines = [
    "• Model: Qwen4-35B-A3B Uncensored oQ4e-MTP (33.3 GB)",
    "• Engine: oMLX + Native MTP (79.7% accept, 2.25 tok/cyc)",
    "• Memory: Resident PLE + Affine8 KV (256K ctx)",
    "• Cache: 4GB Hot RAM + 40GB SSD Prefix Cache (12× TTFT)",
]
for i, line in enumerate(stack_lines):
    draw.text((1006, 708 + i * 24), line, font=f_kpi_sub, fill="#CBD5E1")

# Footer
draw.text(
    (60, 848),
    "Measured on MacBook Pro M4 Pro 64GB (273 GB/s) · macOS 15.2 · Ref: EMNLP 2026 'Watch Your Norms' Eq. 4",
    font=f_foot,
    fill="#64748B",
)

out = Path(__file__).resolve().parent.parent / "assets" / "benchmark_m4pro_eq4.png"
out.parent.mkdir(parents=True, exist_ok=True)
img.save(out, quality=95)
print("Saved:", out)
