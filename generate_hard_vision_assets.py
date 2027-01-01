"""Generate deterministic hard real-world vision & 4-frame video sequence PNGs for VeriBench v1.

Zero personal data. Uses Pillow only. Produces:
  1. hvis_mobile_photo.png   : Simulated smartphone camera photo (tilt, noise, glare, low contrast)
  2. hvis_dense_table.png    : 14-row x 6-column tiny-font telemetry spreadsheet screenshot
  3. hvis_spec_page1.png     : Technical datasheet Rev A (page 1)
  4. hvis_spec_page2.png     : Technical datasheet Rev B (page 2)
  5. hvis_vid1_f1..f4.png    : 4-frame sequential video (GPU telemetry anomaly timeline)
  6. hvis_vid2_f1..f4.png    : 4-frame sequential video (3-crate conveyor & quarantine tracking)
"""
from __future__ import annotations

import math
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _font(size: int, bold: bool = False):
    cands = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold else
        ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for p in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _make_mobile_photo(path: Path) -> None:
    """Tilted, noisy, glared, low-contrast photo of a hardware rack status card."""
    W, H = 960, 580
    img = Image.new("RGB", (W, H), (28, 30, 35))
    d = ImageDraw.Draw(img)
    # Dark charcoal bezel + slightly washed LCD panel
    d.rounded_rectangle((70, 55, 890, 525), radius=18, fill=(44, 48, 54), outline=(72, 78, 86), width=3)
    d.rectangle((105, 92, 855, 490), fill=(52, 57, 63), outline=(85, 92, 100), width=2)
    d.text((130, 112), "FIELD RACK DIAGNOSTIC — NODE HK-B14", fill=(182, 190, 198), font=_font(22, True))
    d.line((130, 148, 830, 148), fill=(95, 102, 110), width=2)
    rows = [
        ("Serial Tag", "RX79-XTX-4482"),
        ("Core Voltage", "1085 mV (Undervolt)"),
        ("Ambient Intake", "26.5 C"),
        ("Junction Peak", "79.5 C"),
        ("VRM Efficiency", "91.4 %"),
        ("BIOS Revision", "F14c-ROCm10"),
    ]
    for idx, (k, v) in enumerate(rows):
        y = 172 + idx * 48
        d.text((140, y), k, fill=(150, 158, 166), font=_font(18))
        d.text((430, y), v, fill=(205, 212, 218), font=_font(19, True))

    # Add slight camera tilt (-3.2 deg)
    img = img.rotate(-3.2, resample=Image.BICUBIC, expand=False, fillcolor=(22, 24, 28))
    # Add diagonal glare + deterministic sensor grain
    rng = random.Random(20261227)
    px = img.load()
    for y in range(H):
        for x in range(W):
            r, g, b = px[x, y]
            # Diagonal glare band across top-right to middle
            dist = abs((x - 520) * 0.65 + (y - 210) * 0.76)
            glare = int(max(0.0, 38.0 * math.exp(-(dist * dist) / (2 * 95 * 95))))
            noise = rng.randint(-14, 14)
            px[x, y] = (
                max(0, min(255, r + glare + noise)),
                max(0, min(255, g + glare + noise)),
                max(0, min(255, b + glare + noise)),
            )
    img = img.filter(ImageFilter.GaussianBlur(radius=0.55))
    img.save(path)


def _make_dense_table(path: Path) -> None:
    """14-row x 6-column small-font cluster spreadsheet screenshot."""
    W, H = 980, 560
    img = Image.new("RGB", (W, H), (248, 250, 252))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 44), fill=(15, 23, 42))
    d.text((18, 12), "Cluster Telemetry Sheet — Q4 Audit (All Values Exact)", fill=(241, 245, 249), font=_font(16, True))

    cols = ["Node_ID", "Region", "Status", "VRAM_GB", "Latency_ms", "Temp_C"]
    xs = [18, 180, 310, 445, 610, 795]
    d.rectangle((10, 54, W - 10, 82), fill=(226, 232, 240))
    for cx, title in zip(xs, cols):
        d.text((cx, 60), title, fill=(15, 23, 42), font=_font(13, True))

    # Ground truth for Region=HK & Status=WARN:
    #   HK-03: VRAM 19.4, Lat 142
    #   HK-07: VRAM 21.6, Lat 188  <-- highest latency among HK+WARN!
    #   HK-11: VRAM 18.2, Lat 115
    # Sum VRAM_GB (HK + WARN) = 19.4 + 21.6 + 18.2 = 59.2!
    rows = [
        ("SG-01", "SG", "OK",   "16.2", "44",  "54"),
        ("HK-01", "HK", "OK",   "17.5", "51",  "58"),
        ("JP-02", "JP", "WARN", "22.1", "195", "76"),
        ("HK-02", "HK", "OK",   "15.8", "48",  "55"),
        ("HK-03", "HK", "WARN", "19.4", "142", "72"),
        ("SG-04", "SG", "WARN", "20.5", "163", "74"),
        ("US-05", "US", "OK",   "14.0", "39",  "50"),
        ("HK-06", "HK", "OK",   "16.9", "53",  "59"),
        ("HK-07", "HK", "WARN", "21.6", "188", "79"),
        ("JP-08", "JP", "OK",   "17.1", "46",  "57"),
        ("HK-09", "HK", "OK",   "18.0", "61",  "60"),
        ("SG-10", "SG", "OK",   "15.3", "42",  "52"),
        ("HK-11", "HK", "WARN", "18.2", "115", "71"),
        ("US-12", "US", "WARN", "23.0", "210", "82"),
    ]
    for i, row in enumerate(rows):
        y = 84 + i * 32
        bg = (255, 255, 255) if i % 2 == 0 else (241, 245, 249)
        d.rectangle((10, y, W - 10, y + 31), fill=bg, outline=(226, 232, 240))
        for cx, val in zip(xs, row):
            col = (185, 28, 28) if val == "WARN" else ((22, 101, 52) if val == "OK" else (30, 41, 59))
            d.text((cx, y + 7), val, fill=col, font=_font(12, val in ("WARN", "OK")))
    d.text((18, 536), "Note: Filter STRICTLY on Region=HK AND Status=WARN. Ignore JP/SG/US WARN rows.", fill=(100, 116, 139), font=_font(11))
    img.save(path)


def _make_spec_sheets(p1: Path, p2: Path) -> None:
    """Two dense technical datasheet pages (Rev A vs Rev B) for cross-page delta audit."""
    def _render(path: Path, rev: str, items: list[tuple[str, str, str]]):
        W, H = 900, 560
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W, 62), fill=(30, 41, 59))
        d.text((24, 16), f"POWER & THERMAL DATASHEET — BOARD {rev}", fill=(255, 255, 255), font=_font(22, True))
        d.rectangle((24, 84, W - 24, 116), fill=(226, 232, 240))
        d.text((38, 92), "Parameter Code", fill=(15, 23, 42), font=_font(14, True))
        d.text((380, 92), "Specification Value", fill=(15, 23, 42), font=_font(14, True))
        d.text((660, 92), "Tolerance / Note", fill=(15, 23, 42), font=_font(14, True))
        for i, (k, v, n) in enumerate(items):
            y = 122 + i * 48
            if i % 2 == 1:
                d.rectangle((24, y, W - 24, y + 46), fill=(248, 250, 252))
            d.line((24, y + 46, W - 24, y + 46), fill=(226, 232, 240))
            d.text((38, y + 13), k, fill=(30, 41, 59), font=_font(14, True))
            d.text((380, y + 13), v, fill=(15, 23, 42), font=_font(15))
            d.text((660, y + 13), n, fill=(100, 116, 139), font=_font(13))
        img.save(path)

    # Deltas (Rev B minus Rev A):
    #   TBP_MAX_W      : 410 - 355 = +55 W
    #   VRM_PHASES     : 20 - 16   = +4 phases
    #   TJ_THROTTLE_C  : 105 - 110 = -5 C (lowered by 5 C)
    _render(p1, "REV-A (2025 Baseline)", [
        ("TBP_MAX_W", "355 W", "Continuous dual-8pin"),
        ("VRM_PHASES", "16 phases", "70A Smart Power Stage"),
        ("VRAM_BUS_BITS", "384-bit", "GDDR6 20 Gbps"),
        ("TJ_THROTTLE_C", "110 C", "Hardware thermal trip"),
        ("FAN_ZERO_RPM_C", "50 C", "Hysteresis 5 C"),
        ("PCIE_LINK", "Gen4 x16", "31.5 GB/s unidirectional"),
        ("IDLE_DRAW_W", "24 W", "Single 4K60 monitor"),
        ("BIOS_FLASH_MB", "32 MB", "Dual SPI switch"),
    ])
    _render(p2, "REV-B (2026 Workstation)", [
        ("TBP_MAX_W", "410 W", "Triple-8pin +15% PL"),
        ("VRM_PHASES", "20 phases", "90A Smart Power Stage"),
        ("VRAM_BUS_BITS", "384-bit", "GDDR6 20 Gbps"),
        ("TJ_THROTTLE_C", "105 C", "Stricter acoustic cap"),
        ("FAN_ZERO_RPM_C", "50 C", "Hysteresis 5 C"),
        ("PCIE_LINK", "Gen4 x16", "31.5 GB/s unidirectional"),
        ("IDLE_DRAW_W", "21 W", "Single 4K60 monitor"),
        ("BIOS_FLASH_MB", "32 MB", "Dual SPI switch"),
    ])


def _make_video1_frames(paths: list[Path]) -> None:
    """4-frame video sequence: GPU telemetry anomaly at t=00:10, throttled recovery at t=00:15."""
    frames = [
        ("FRAME 1/4 | t = 00:00", "NORMAL",   "2610 MHz", "52 C", "0 /s",    "148.2 t/s", (34, 197, 94),  0.35),
        ("FRAME 2/4 | t = 00:05", "WARMING",  "2640 MHz", "64 C", "120 /s",  "144.0 t/s", (234, 179, 8),  0.58),
        ("FRAME 3/4 | t = 00:10", "ECC SPIKE","2660 MHz", "81 C", "6420 /s", "109.5 t/s", (239, 68, 68),  0.94),
        ("FRAME 4/4 | t = 00:15", "RECOVERED","2570 MHz", "61 C", "0 /s",    "141.6 t/s", (56, 189, 248), 0.50),
    ]
    W, H = 820, 400
    for p, (ts, state, clk, tmp, ecc, tps, col, bar_frac) in zip(paths, frames):
        img = Image.new("RGB", (W, H), (15, 23, 42))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W, 54), fill=(30, 41, 59))
        d.text((22, 15), ts, fill=(248, 250, 252), font=_font(22, True))
        d.rounded_rectangle((590, 10, 795, 44), radius=8, fill=col)
        d.text((612, 16), state, fill=(15, 23, 42), font=_font(18, True))

        cards = [("VRAM Clock", clk), ("Hotspot Temp", tmp), ("ECC Retries", ecc), ("Decode Speed", tps)]
        for i, (k, v) in enumerate(cards):
            x0 = 28 + (i % 2) * 390
            y0 = 78 + (i // 2) * 110
            d.rounded_rectangle((x0, y0, x0 + 365, y0 + 92), radius=10, fill=(30, 41, 59), outline=(71, 85, 105), width=2)
            d.text((x0 + 18, y0 + 14), k, fill=(148, 163, 184), font=_font(16))
            d.text((x0 + 18, y0 + 44), v, fill=(248, 250, 252), font=_font(26, True))

        # Thermal load bar
        d.text((28, 312), "Thermal / Error Pressure", fill=(148, 163, 184), font=_font(15))
        d.rounded_rectangle((28, 338, 785, 372), radius=8, fill=(30, 41, 59), outline=(71, 85, 105), width=2)
        d.rounded_rectangle((32, 342, 32 + int(749 * bar_frac), 368), radius=6, fill=col)
        img.save(p)


def _make_video2_frames(paths: list[Path]) -> None:
    """4-frame video sequence: 3 color-coded crates moving across warehouse zones; B-BLUE diverted to Quarantine in Frame 3."""
    zones = ["DOCK", "SCANNER", "BELT", "BAY-1", "BAY-2", "QUARANTINE"]
    zpos = {
        "DOCK":       (30, 110, 165, 290),
        "SCANNER":    (185, 110, 320, 290),
        "BELT":       (340, 110, 475, 290),
        "BAY-1":      (505, 85,  660, 185),
        "BAY-2":      (505, 200, 660, 300),
        "QUARANTINE": (685, 130, 845, 270),
    }
    colors = {"A-RED": (239, 68, 68), "B-BLUE": (59, 130, 246), "C-GREEN": (34, 197, 94)}
    # State timeline:
    # Frame 1 (t=0s):  A-RED@DOCK,     B-BLUE@DOCK,    C-GREEN@DOCK
    # Frame 2 (t=4s):  A-RED@SCANNER,  B-BLUE@SCANNER, C-GREEN@DOCK
    # Frame 3 (t=8s):  A-RED@BELT,     B-BLUE@QUARANTINE (ALERT!), C-GREEN@SCANNER
    # Frame 4 (t=12s): A-RED@BAY-1,    B-BLUE@QUARANTINE,          C-GREEN@BAY-2
    timeline = [
        ("VIDEO FRAME 1 / 4 (t = 0s)",  {"A-RED": "DOCK",    "B-BLUE": "DOCK",       "C-GREEN": "DOCK"}),
        ("VIDEO FRAME 2 / 4 (t = 4s)",  {"A-RED": "SCANNER", "B-BLUE": "SCANNER",    "C-GREEN": "DOCK"}),
        ("VIDEO FRAME 3 / 4 (t = 8s)",  {"A-RED": "BELT",    "B-BLUE": "QUARANTINE", "C-GREEN": "SCANNER"}),
        ("VIDEO FRAME 4 / 4 (t = 12s)", {"A-RED": "BAY-1",   "B-BLUE": "QUARANTINE", "C-GREEN": "BAY-2"}),
    ]
    W, H = 880, 360
    for p, (title, locs) in zip(paths, timeline):
        img = Image.new("RGB", (W, H), (248, 250, 252))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W, 52), fill=(15, 23, 42))
        d.text((22, 14), title, fill=(248, 250, 252), font=_font(20, True))
        # Draw zones
        for z, (x0, y0, x1, y1) in zpos.items():
            fill = (254, 242, 242) if z == "QUARANTINE" else (241, 245, 249)
            out = (220, 38, 38) if z == "QUARANTINE" else (148, 163, 184)
            d.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=fill, outline=out, width=2)
            d.text((x0 + 10, y0 + 8), z, fill=(30, 41, 59), font=_font(14, True))
        # Draw crates grouped by zone
        by_zone: dict[str, list[str]] = {}
        for crate, z in locs.items():
            by_zone.setdefault(z, []).append(crate)
        for z, crates in by_zone.items():
            x0, y0, x1, y1 = zpos[z]
            for idx, crate in enumerate(crates):
                cy = y0 + 36 + idx * 42
                d.rounded_rectangle((x0 + 12, cy, x1 - 12, cy + 34), radius=6, fill=colors[crate])
                d.text((x0 + 22, cy + 8), crate, fill=(255, 255, 255), font=_font(14, True))
        d.text((24, 324), "Legend: Track exact crate movements across all 4 sequential frames.", fill=(100, 116, 139), font=_font(13))
        img.save(p)


def ensure_hard_vision_assets() -> dict[str, Path | list[Path]]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    p_mob = ASSETS_DIR / "hvis_mobile_photo.png"
    p_tbl = ASSETS_DIR / "hvis_dense_table.png"
    p_s1 = ASSETS_DIR / "hvis_spec_page1.png"
    p_s2 = ASSETS_DIR / "hvis_spec_page2.png"
    v1 = [ASSETS_DIR / f"hvis_vid1_f{i}.png" for i in range(1, 5)]
    v2 = [ASSETS_DIR / f"hvis_vid2_f{i}.png" for i in range(1, 5)]
    if not p_mob.is_file():
        _make_mobile_photo(p_mob)
    if not p_tbl.is_file():
        _make_dense_table(p_tbl)
    if not (p_s1.is_file() and p_s2.is_file()):
        _make_spec_sheets(p_s1, p_s2)
    if not all(p.is_file() for p in v1):
        _make_video1_frames(v1)
    if not all(p.is_file() for p in v2):
        _make_video2_frames(v2)
    return {
        "mobile_photo": p_mob,
        "dense_table": p_tbl,
        "spec_page1": p_s1,
        "spec_page2": p_s2,
        "vid1": v1,
        "vid2": v2,
    }


if __name__ == "__main__":
    res = ensure_hard_vision_assets()
    print("Generated hard_vision assets:", {k: (len(v) if isinstance(v, list) else v.name) for k, v in res.items()})
