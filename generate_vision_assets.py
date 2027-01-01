"""Generate 5 deterministic, crisp, high-contrast synthetic PNG benchmark assets for `veribench-local`.

Zero personal screenshots or private data — anyone on lcz.me can regenerate identical
vision test images and verify exact ground-truth answers.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msjhbd.ttc" if bold else r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_gpu_dashboard(path: Path, title: str, voltage: str, pl: str, vram: str, timing: str, temp: str, hotspot: str, ecc: str, tg: str):
    img = Image.new("RGB", (1024, 620), "#12151f")
    d = ImageDraw.Draw(img)
    f_h = _font(30, True)
    f_sub = _font(20, True)
    f_val = _font(34, True)
    f_lbl = _font(19, False)

    d.rectangle([0, 0, 1024, 72], fill="#1b2233")
    d.text((28, 18), title, fill="#ffffff", font=f_h)
    d.text((730, 24), "RX 7900 XTX 24GB (gfx1100)", fill="#7ea6ff", font=f_sub)

    cards = [
        ("GPU Voltage", voltage, "#58c4ff"),
        ("Power Limit", pl, "#38c172"),
        ("VRAM Max Clock", vram, "#f5b942"),
        ("Memory Timing", timing, "#c792ea"),
        ("GPU Temp / Hotspot", f"{temp} / {hotspot}", "#ff7b72"),
        ("GDDR6 ECC Retries", ecc, "#ffa657"),
        ("Decode Speed (TG)", tg, "#38c172"),
        ("SmartAccess Memory", "Enabled (ON)", "#79c0ff"),
    ]
    for idx, (lbl, val, col) in enumerate(cards):
        c, r = idx % 2, idx // 2
        x0, y0 = 28 + c * 494, 96 + r * 124
        d.rounded_rectangle([x0, y0, x0 + 474, y0 + 106], radius=12, fill="#1c2233", outline="#323d57", width=2)
        d.text((x0 + 20, y0 + 14), lbl, fill="#9aa9c4", font=f_lbl)
        d.text((x0 + 20, y0 + 48), val, fill=col, font=f_val)
    img.save(path, "PNG")


def _make_invoice(path: Path):
    img = Image.new("RGB", (1024, 620), "#ffffff")
    d = ImageDraw.Draw(img)
    f_h = _font(30, True)
    f_b = _font(21, True)
    f_t = _font(20, False)

    d.rectangle([0, 0, 1024, 80], fill="#1d2d50")
    d.text((32, 22), "HARDWARE PROCUREMENT INVOICE  #INV-2026-089", fill="#ffffff", font=f_h)

    headers = [("Item", 36), ("Qty", 500), ("Unit Price (HK$)", 610), ("Line Total (HK$)", 820)]
    d.rectangle([28, 100, 996, 146], fill="#eef2f9", outline="#cbd5e1", width=2)
    for label, x in headers:
        d.text((x, 112), label, fill="#1e293b", font=f_b)

    rows = [
        ("AMD Radeon RX 7900 XTX 24GB", "2", "8,400", "16,800"),
        ("AMD Ryzen 9 9950X3D Processor", "1", "5,600", "5,600"),
        ("DDR5-6000 CL30 64GB Kit (2x32GB)", "2", "1,950", "3,900"),
        ("NVMe Gen4 SSD 4TB Enterprise", "3", "2,500", "7,500"),
    ]
    # Subtotal = 16800 + 5600 + 3900 + 7500 = 33,800
    # Corporate Discount 10% = -3,380 -> Net = 30,420
    # Shipping & Calibration = +1,200 -> Final Payable = 31,620
    for i, row in enumerate(rows):
        y = 162 + i * 58
        d.line([(28, y + 44), (996, y + 44)], fill="#e2e8f0", width=1)
        for val, (_, x) in zip(row, headers):
            d.text((x, y + 8), val, fill="#0f172a", font=f_t)

    d.rounded_rectangle([490, 412, 996, 588], radius=10, fill="#f8fafc", outline="#94a3b8", width=2)
    d.text((515, 428), "Subtotal:  HK$33,800", fill="#334155", font=f_b)
    d.text((515, 466), "Member Discount (10%):  -HK$3,380", fill="#dc2626", font=f_b)
    d.text((515, 504), "Express Calibration Fee:  +HK$1,200", fill="#334155", font=f_b)
    d.text((515, 544), "FINAL PAYABLE:  (Compute Exact Net)", fill="#1d4ed8", font=f_b)
    img.save(path, "PNG")


def _make_bar_chart(path: Path):
    img = Image.new("RGB", (1024, 600), "#10141e")
    d = ImageDraw.Draw(img)
    f_h = _font(28, True)
    f_b = _font(22, True)
    f_t = _font(20, False)

    d.text((36, 24), "RX 7900 XTX Single-Card Decode Throughput (Qwen4-35B-A3B)", fill="#ffffff", font=f_h)
    bars = [
        ("ROCm 10.1 (Radiance)", 444, "#38c172"),
        ("ROCm 10.0 (llama.cpp)", 168, "#58a6ff"),
        ("ROCm 7.2 (Radiance)", 141, "#f5b942"),
        ("Vulkan (llama.cpp)", 89, "#ef5350"),
    ]
    max_v = 480
    x_left, y_base, plot_h = 110, 490, 360
    d.line([(x_left, 110), (x_left, y_base), (960, y_base)], fill="#64748b", width=3)
    for i, (lbl, val, col) in enumerate(bars):
        bx0 = x_left + 55 + i * 205
        bh = int(val / max_v * plot_h)
        by0 = y_base - bh
        d.rectangle([bx0, by0, bx0 + 125, y_base], fill=col)
        d.text((bx0 + 18, by0 - 34), f"{val} t/s", fill="#ffffff", font=f_b)
        d.text((bx0 - 15, y_base + 18), lbl, fill="#cbd5e1", font=f_t)
    img.save(path, "PNG")


def _make_flowchart(path: Path):
    img = Image.new("RGB", (1060, 560), "#0f172a")
    d = ImageDraw.Draw(img)
    f_h = _font(26, True)
    f_b = _font(20, True)
    f_t = _font(18, False)

    d.text((30, 22), "Local AI Workstation Pipeline & Win11 WDDM Guard Architecture", fill="#f8fafc", font=f_h)

    nodes = [
        (36, 110, 240, 200, "Client / Hermes\n(Audio or Text)", "#1e3a8a", "#60a5fa"),
        (310, 110, 550, 200, "Plus Gateway\nPort 8084", "#14532d", "#4ade80"),
        (620, 110, 860, 200, "Whisper CPU\nlarge-v3-turbo", "#581c87", "#c084fc"),
        (310, 310, 550, 410, "VRAM Check\n<= 21.0 GiB?", "#78350f", "#fbbf24"),
        (620, 280, 990, 370, "YES -> Fast GPU Path\nQwen4:8081 / Muse:8084", "#064e3b", "#34d399"),
        (620, 410, 990, 500, "NO -> WDDM PCIe Spill\nSlowdown 4x - 8x!", "#7f1d1d", "#f87171"),
    ]
    for x0, y0, x1, y1, txt, fill, out in nodes:
        d.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=fill, outline=out, width=3)
        d.multiline_text((x0 + 18, y0 + 20), txt, fill="#ffffff", font=f_b, spacing=6)

    arrows = [
        ((240, 155), (310, 155)),
        ((550, 155), (620, 155)),
        ((430, 200), (430, 310)),
        ((550, 345), (620, 325)),
        ((550, 375), (620, 455)),
    ]
    for (x0, y0), (x1, y1) in arrows:
        d.line([(x0, y0), (x1, y1)], fill="#e2e8f0", width=4)
        d.ellipse([x1 - 5, y1 - 5, x1 + 5, y1 + 5], fill="#38bdf8")

    d.text((38, 460), "Key Rule: Keep gpu-headroom-mib >= 2560 (160K) or 2048 (512K)", fill="#93c5fd", font=f_t)
    img.save(path, "PNG")


def ensure_assets() -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "gpu_safe": ASSETS_DIR / "vis_gpu_safe.png",
        "gpu_ecc_storm": ASSETS_DIR / "vis_gpu_ecc_storm.png",
        "invoice": ASSETS_DIR / "vis_invoice.png",
        "bar_chart": ASSETS_DIR / "vis_bar_chart.png",
        "flowchart": ASSETS_DIR / "vis_flowchart.png",
    }
    _make_gpu_dashboard(
        paths["gpu_safe"], "AMD Adrenalin — Profile A (Safe)",
        "1100 mV", "+15%", "2580 MHz", "Fast Timing", "42 C", "48 C", "0 / sec", "136.8 t/s",
    )
    _make_gpu_dashboard(
        paths["gpu_ecc_storm"], "AMD Adrenalin — Profile B (Overclocked)",
        "1100 mV", "+15%", "2650 MHz", "Fast Timing", "49 C", "62 C", "4820 / sec", "117.4 t/s",
    )
    _make_invoice(paths["invoice"])
    _make_bar_chart(paths["bar_chart"])
    _make_flowchart(paths["flowchart"])
    return paths


if __name__ == "__main__":
    p = ensure_assets()
    for k, v in p.items():
        print(f"Generated {k}: {v} ({v.stat().st_size} bytes)")
