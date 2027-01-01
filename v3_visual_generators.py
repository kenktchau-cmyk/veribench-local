"""Procedural Pillow visual generators + scene-graph oracles for VeriBench v1 (Hard & Expert).

All images are 100% seed-driven, zero-overlap, deterministic, with exact ground-truth oracles:
  - vis_h01: Multi-series bar chart (positive & negative values, randomized legend order & colors)
  - vis_e01: 8-node weighted network topology diagram with bandwidth & DOWN edges (Dijkstra oracle)
  - hv_h01 : 4-panel warehouse reconciliation dashboard (Stock, Deltas, Bay Map, Capacities)
  - hv_e01 : 6x6 weighted grid maze with obstacles & ordered keys K1->K2->GOAL (State-space Dijkstra oracle)
"""
from __future__ import annotations

import hashlib
import heapq
import math
from pathlib import Path
import random
from typing import Any

from PIL import Image, ImageDraw, ImageFont

V3_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "v3"


def derive_seed(master_seed: int, task_id: str, variant: int, namespace: str) -> int:
    payload = f"LCZ-v3:{master_seed}:{task_id}:{variant}:{namespace}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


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


def gen_vis_h01(master_seed: int, variant: int = 1) -> tuple[Path, dict[str, Any]]:
    """Multi-series bar chart with negative values & randomized legend order."""
    V3_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(derive_seed(master_seed, "vis_h01", variant, "scene"))
    cats = ["HK-North", "HK-South", "Kowloon", "TsuenWan", "Shatin"]
    series_names = ["RevDelta", "CostDelta", "NetDelta"]
    palette = [(37, 99, 235), (220, 38, 38), (22, 163, 74)]
    legend_order = [0, 1, 2]
    rng.shuffle(legend_order)

    # Guarantee 2-3 categories satisfy RevDelta >= 12 AND CostDelta < 0
    data: dict[str, list[int]] = {}
    qual_idx = set(rng.sample(range(len(cats)), 3))
    for i, c in enumerate(cats):
        if i in qual_idx:
            rev = rng.randint(14, 34)
            cost = -rng.randint(4, 18)
        else:
            if rng.random() < 0.5:
                rev = rng.randint(-12, 9)
                cost = -rng.randint(3, 14)
            else:
                rev = rng.randint(14, 30)
                cost = rng.randint(3, 16)
        net = rev - cost  # e.g. 20 - (-5) = 25
        data[c] = [rev, cost, net]

    W, H = 980, 560
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 52), fill=(15, 23, 42))
    d.text((20, 14), f"Quarterly Regional Deltas (USD k) — Seed {master_seed}", fill=(248, 250, 252), font=_font(20, True))

    # Randomized legend at top right
    lx = 460
    for idx_pos, s_i in enumerate(legend_order):
        bx = lx + idx_pos * 165
        d.rectangle((bx, 66, bx + 18, 84), fill=palette[s_i])
        d.text((bx + 24, 66), series_names[s_i], fill=(15, 23, 42), font=_font(15, True))

    # Plot area: y in [-25, +55]
    y_min, y_max = -25, 55
    x0, y0, x1, y1 = 80, 105, 940, 485
    def y_px(v: float) -> int:
        return int(y1 - (v - y_min) / (y_max - y_min) * (y1 - y0))

    zero_y = y_px(0)
    for gv in range(-20, 60, 10):
        gy = y_px(gv)
        col = (30, 41, 59) if gv == 0 else (226, 232, 240)
        d.line((x0, gy, x1, gy), fill=col, width=(2 if gv == 0 else 1))
        d.text((28, gy - 8), f"{gv:+d}" if gv != 0 else "0", fill=(71, 85, 105), font=_font(13))

    group_w = (x1 - x0) // len(cats)
    bar_w = 34
    for gi, c in enumerate(cats):
        gx = x0 + gi * group_w + 26
        vals = data[c]
        for si in range(3):
            v = vals[si]
            bx0 = gx + si * (bar_w + 6)
            by = y_px(v)
            top, bot = (by, zero_y) if v >= 0 else (zero_y, by)
            d.rectangle((bx0, top, bx0 + bar_w, bot), fill=palette[si])
            ty = top - 18 if v >= 0 else bot + 3
            d.text((bx0 + 2, ty), f"{v:+d}", fill=(15, 23, 42), font=_font(12, True))
        d.text((gx + 16, y1 + 14), c, fill=(15, 23, 42), font=_font(14, True))

    d.text((24, H - 28), "Exact bar labels shown in USD k. Filter carefully using legend colors.", fill=(100, 116, 139), font=_font(12))
    out_p = V3_ASSETS_DIR / f"vis_h01_s{master_seed}_v{variant}.png"
    img.save(out_p)

    qual = [c for c in cats if data[c][0] >= 12 and data[c][1] < 0]
    qual_sorted = sorted(qual, key=lambda c: (-data[c][2], c))
    sum_net = sum(data[c][2] for c in qual)
    return out_p, {
        "data": data,
        "qualifying_ranked": qual_sorted,
        "sum_net_delta": sum_net,
        "top_category": qual_sorted[0],
    }


def gen_vis_e01(master_seed: int, variant: int = 1) -> tuple[Path, dict[str, Any]]:
    """8-node network diagram with latency, bandwidth, and DOWN links + Dijkstra oracle."""
    V3_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(derive_seed(master_seed, "vis_e01", variant, "scene"))
    # Fixed clean non-overlapping 8-node coordinates
    coords = {
        "N0": (90, 260),
        "N1": (290, 115),
        "N2": (290, 260),
        "N3": (290, 405),
        "N4": (560, 115),
        "N5": (560, 260),
        "N6": (560, 405),
        "N7": (810, 260),
    }
    base_edges = [
        ("N0", "N1"), ("N0", "N2"), ("N0", "N3"),
        ("N1", "N4"), ("N1", "N5"),
        ("N2", "N4"), ("N2", "N5"), ("N2", "N6"),
        ("N3", "N5"), ("N3", "N6"),
        ("N4", "N7"), ("N5", "N7"), ("N6", "N7"),
    ]
    min_bw = 40
    # Retry until a clean unique-ish feasible path exists that isn't trivially the unconstrained shortest
    for _ in range(50):
        edges = []
        down_set = set(rng.sample(range(len(base_edges)), 2))
        for idx, (u, v) in enumerate(base_edges):
            lat = rng.randint(4, 24)
            bw = rng.choice([20, 25, 40, 50, 60, 80, 100])
            up = idx not in down_set
            edges.append((u, v, lat, bw, up))
        # Dijkstra on filtered graph (bw >= min_bw and up)
        adj: dict[str, list[tuple[str, int]]] = {n: [] for n in coords}
        for u, v, lat, bw, up in edges:
            if up and bw >= min_bw:
                adj[u].append((v, lat))
                adj[v].append((u, lat))
        pq = [(0, "N0", ["N0"])]
        best = {}
        opt_lat, opt_path = None, None
        while pq:
            cost, u, path = heapq.heappop(pq)
            if u in best:
                continue
            best[u] = cost
            if u == "N7":
                opt_lat, opt_path = cost, path
                break
            for v, w in adj[u]:
                if v not in best:
                    heapq.heappush(pq, (cost + w, v, path + [v]))
        if opt_lat is not None and len(opt_path) >= 4:
            break

    W, H = 920, 520
    img = Image.new("RGB", (W, H), (248, 250, 252))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 50), fill=(15, 23, 42))
    d.text((20, 13), f"Optical Backbone Topology — Requirement: BW >= {min_bw}G, Skip RED DOWN Links", fill=(248, 250, 252), font=_font(17, True))

    # Draw edges + offset labels cleanly
    for u, v, lat, bw, up in edges:
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        col = (220, 38, 38) if not up else ((22, 163, 74) if bw >= min_bw else (148, 163, 184))
        w = 3 if up else 2
        d.line((x0, y0, x1, y1), fill=col, width=w)
        # Put label at 0.36 along edge to avoid middle intersection overlaps on diagonals!
        frac = 0.50 if y0 == y1 else (0.34 if y1 > y0 else 0.66)
        mx = int(x0 + (x1 - x0) * frac)
        my = int(y0 + (y1 - y0) * frac) - 10
        lbl = f"{lat}ms/{bw}G" + (" [DOWN]" if not up else "")
        tw = len(lbl) * 7 + 8
        d.rectangle((mx - tw // 2, my - 2, mx + tw // 2, my + 16), fill=(255, 255, 255), outline=col)
        d.text((mx - tw // 2 + 4, my), lbl, fill=col, font=_font(11, True))

    for n, (nx, ny) in coords.items():
        fill = (37, 99, 235) if n in ("N0", "N7") else (30, 41, 59)
        d.ellipse((nx - 24, ny - 24, nx + 24, ny + 24), fill=fill, outline=(255, 255, 255), width=3)
        d.text((nx - 12, ny - 9), n, fill=(255, 255, 255), font=_font(15, True))

    out_p = V3_ASSETS_DIR / f"vis_e01_s{master_seed}_v{variant}.png"
    img.save(out_p)
    return out_p, {
        "min_bw": min_bw,
        "edges": edges,
        "opt_latency": opt_lat,
        "opt_path": opt_path,
    }


def gen_hv_h01(master_seed: int, variant: int = 1) -> tuple[Path, dict[str, Any]]:
    """4-panel warehouse reconciliation image (Stock, Deltas, SKU->Bay Map, Bay Capacities)."""
    V3_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(derive_seed(master_seed, "hv_h01", variant, "scene"))
    skus = ["SKU-A1", "SKU-B2", "SKU-C3", "SKU-D4", "SKU-E5", "SKU-F6"]
    bays = ["BAY-1", "BAY-2", "BAY-3"]
    stock = {s: rng.randint(40, 95) for s in skus}
    deltas = {s: rng.choice([-25, -15, -10, +20, +35, +45, +55]) for s in skus}
    sku_bay = {skus[i]: bays[i % 3] for i in range(len(skus))}
    # Compute post-delta bay totals & set capacities so 1 or 2 bays are overloaded
    bay_final = {b: 0 for b in bays}
    for s in skus:
        bay_final[sku_bay[s]] += max(0, stock[s] + deltas[s])
    caps = {}
    overloaded = rng.sample(bays, 2)
    for b in bays:
        if b in overloaded:
            caps[b] = max(50, bay_final[b] - rng.randint(15, 45))
        else:
            caps[b] = bay_final[b] + rng.randint(25, 60)

    W, H = 1040, 620
    img = Image.new("RGB", (W, H), (241, 245, 249))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 48), fill=(15, 23, 42))
    d.text((20, 12), f"4-Panel Warehouse Reconciliation Dashboard — Seed {master_seed}", fill=(248, 250, 252), font=_font(19, True))

    def draw_panel(box, title, headers, rows, accent):
        x0, y0, x1, y1 = box
        d.rounded_rectangle(box, radius=10, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
        d.rectangle((x0, y0, x1, y0 + 34), fill=accent)
        d.text((x0 + 14, y0 + 8), title, fill=(255, 255, 255), font=_font(14, True))
        col_w = (x1 - x0 - 24) // len(headers)
        for ci, h in enumerate(headers):
            d.text((x0 + 16 + ci * col_w, y0 + 44), h, fill=(71, 85, 105), font=_font(13, True))
        d.line((x0 + 12, y0 + 64, x1 - 12, y0 + 64), fill=(226, 232, 240))
        for ri, r in enumerate(rows):
            ry = y0 + 72 + ri * 28
            for ci, val in enumerate(r):
                d.text((x0 + 16 + ci * col_w, ry), str(val), fill=(15, 23, 42), font=_font(13))

    draw_panel((20, 64, 510, 326), "PANEL A — Current Stock", ["SKU", "Units On Hand"], [(s, stock[s]) for s in skus], (30, 64, 175))
    draw_panel((530, 64, 1020, 326), "PANEL B — Net Shipment Deltas", ["SKU", "Delta (+/-)"], [(s, f"{deltas[s]:+d}") for s in skus], (124, 58, 237))
    draw_panel((20, 344, 510, 598), "PANEL C — Storage Assignment", ["SKU", "Assigned Bay"], [(s, sku_bay[s]) for s in skus], (15, 118, 110))
    draw_panel((530, 344, 1020, 598), "PANEL D — Bay Max Capacities", ["Bay", "Max Units"], [(b, caps[b]) for b in bays], (185, 28, 28))

    out_p = V3_ASSETS_DIR / f"hv_h01_s{master_seed}_v{variant}.png"
    img.save(out_p)
    over_bays = sorted([b for b in bays if bay_final[b] > caps[b]])
    relocate = sum(max(0, bay_final[b] - caps[b]) for b in bays)
    return out_p, {
        "bay_final": bay_final,
        "caps": caps,
        "overloaded_bays": over_bays,
        "total_relocate": relocate,
    }


def gen_hv_e01(master_seed: int, variant: int = 1) -> tuple[Path, dict[str, Any]]:
    """6x6 weighted grid maze with walls + mud(cost 3) + ordered keys K1 -> K2 -> GOAL (Dijkstra oracle)."""
    V3_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(derive_seed(master_seed, "hv_e01", variant, "scene"))
    N = 6
    start, goal = (0, 0), (5, 5)
    for _ in range(100):
        cells = [(r, c) for r in range(N) for c in range(N) if (r, c) not in (start, goal)]
        rng.shuffle(cells)
        k1, k2 = cells[0], cells[1]
        walls = set(cells[2:9])
        mud = set(cells[9:15])
        # State-space Dijkstra: (cost, r, c, stage) stage 0=need K1, 1=have K1 need K2, 2=have both
        pq = [(0, 0, 0, 0, [(0, 0)])]
        best = {}
        opt_cost, opt_path = None, None
        while pq:
            cost, r, c, st, path = heapq.heappop(pq)
            key = (r, c, st)
            if key in best:
                continue
            best[key] = cost
            if (r, c) == goal and st == 2:
                opt_cost, opt_path = cost, path
                break
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < N and 0 <= nc < N and (nr, nc) not in walls:
                    step_c = 3 if (nr, nc) in mud else 1
                    nst = st
                    if st == 0 and (nr, nc) == k1:
                        nst = 1
                    elif st == 1 and (nr, nc) == k2:
                        nst = 2
                    if (nr, nc, nst) not in best:
                        heapq.heappush(pq, (cost + step_c, nr, nc, nst, path + [(nr, nc)]))
        if opt_cost is not None and opt_cost >= 14:
            break

    cell_px = 86
    pad_l, pad_t = 70, 95
    W = pad_l + N * cell_px + 40
    H = pad_t + N * cell_px + 65
    img = Image.new("RGB", (W, H), (248, 250, 252))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 56), fill=(15, 23, 42))
    d.text((18, 15), "Spatial Grid Routing: S(0,0) -> K1 -> K2 -> G(5,5) | Normal=1, Mud=3, Wall=Blocked", fill=(248, 250, 252), font=_font(14, True))

    for c in range(N):
        d.text((pad_l + c * cell_px + 34, pad_t - 26), f"c={c}", fill=(51, 65, 85), font=_font(13, True))
    for r in range(N):
        d.text((18, pad_t + r * cell_px + 32), f"r={r}", fill=(51, 65, 85), font=_font(13, True))

    for r in range(N):
        for c in range(N):
            x0, y0 = pad_l + c * cell_px, pad_t + r * cell_px
            x1, y1 = x0 + cell_px - 3, y0 + cell_px - 3
            if (r, c) in walls:
                bg, fg, lbl = (15, 23, 42), (248, 250, 252), "WALL"
            elif (r, c) == start:
                bg, fg, lbl = (37, 99, 235), (255, 255, 255), "START\n(0,0)"
            elif (r, c) == goal:
                bg, fg, lbl = (22, 163, 74), (255, 255, 255), "GOAL\n(5,5)"
            elif (r, c) == k1:
                bg, fg, lbl = (234, 179, 8), (15, 23, 42), f"K1 (1st)\n({r},{c})"
            elif (r, c) == k2:
                bg, fg, lbl = (168, 85, 247), (255, 255, 255), f"K2 (2nd)\n({r},{c})"
            elif (r, c) in mud:
                bg, fg, lbl = (254, 215, 170), (154, 52, 18), "MUD\ncost=3"
            else:
                bg, fg, lbl = (255, 255, 255), (100, 116, 139), f"({r},{c})\n1"
            d.rectangle((x0, y0, x1, y1), fill=bg, outline=(148, 163, 184), width=2)
            d.multiline_text((x0 + 10, y0 + 22), lbl, fill=fg, font=_font(13, True))

    d.text((18, H - 36), "4-directional orthogonal moves only. Must visit K1 BEFORE K2, then end at GOAL (5,5). Entry cost into START=0.", fill=(71, 85, 105), font=_font(12))
    out_p = V3_ASSETS_DIR / f"hv_e01_s{master_seed}_v{variant}.png"
    img.save(out_p)
    return out_p, {
        "N": N,
        "start": start,
        "goal": goal,
        "k1": k1,
        "k2": k2,
        "walls": sorted(walls),
        "mud": sorted(mud),
        "opt_cost": opt_cost,
        "opt_path": opt_path,
    }


def gen_hv_ui01(master_seed: int, variant: int = 1) -> tuple[Path, dict[str, Any]]:
    """1280x720 dark-mode IDE + small-font terminal OCR & cross-pane error correlation."""
    V3_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(derive_seed(master_seed, "hv_ui01", variant, "scene"))
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), (24, 24, 32))
    d = ImageDraw.Draw(img)

    # Top title bar
    d.rectangle((0, 0, W, 34), fill=(18, 18, 24))
    d.text((16, 10), "Antigravity IDE — cluster-router (main) — Windows 11", fill=(148, 163, 184), font=_font(12))

    # Left file explorer
    d.rectangle((0, 34, 220, H - 24), fill=(20, 22, 30), outline=(40, 44, 60))
    d.text((12, 46), "EXPLORER", fill=(100, 116, 139), font=_font(11, True))
    files = ["src/router.py", "src/kv_pool.py", "src/health.py", "src/billing.py", "tests/test_kv.py", "config/prod.yaml"]
    active_file = rng.choice(files[:4])
    for i, fn in enumerate(files):
        fy = 70 + i * 24
        if fn == active_file:
            d.rectangle((4, fy - 2, 216, fy + 18), fill=(37, 56, 88))
        d.text((16, fy), fn, fill=(226, 232, 240) if fn == active_file else (148, 163, 184), font=_font(11))

    # Right editor pane (small 11px code font)
    d.rectangle((220, 34, W, 450), fill=(26, 28, 38), outline=(40, 44, 60))
    d.rectangle((220, 34, 410, 62), fill=(34, 38, 52))
    d.text((234, 42), active_file, fill=(248, 250, 252), font=_font(11, True))

    err_line = rng.randint(114, 126)
    port_num = rng.choice([8081, 8084, 8085, 8092, 8110])
    retry_ms = rng.choice([250, 400, 550, 750, 900])
    commit_hex = "".join(rng.choices("0123456789abcdef", k=8))
    err_code = f"E{rng.randint(401, 599)}-{rng.choice(['KV', 'IO', 'TX', 'RT'])}{rng.randint(10, 99)}"
    pid_num = rng.randint(10420, 64890)
    node_id = f"{rng.choice(['hk', 'sg', 'jp', 'uk'])}-gpu-{rng.randint(10, 99)}"

    code_lines = [
        (110, f"class ShardDispatcher:"),
        (111, f"    DEFAULT_PORT = {port_num}"),
        (112, f"    RETRY_BACKOFF_MS = {retry_ms}"),
        (113, f"    def dispatch(self, req_id: str, node: str = '{node_id}'):"),
        (114, f"        slot = self.pool.acquire(req_id, timeout_ms=self.RETRY_BACKOFF_MS)"),
        (115, f"        if slot is None:"),
        (116, f"            raise PoolExhausted('{err_code}', port=self.DEFAULT_PORT)"),
        (117, f"        return self.execute_on_slot(slot, req_id)"),
        (118, f"    def health_summary(self):"),
        (119, f"        return {{'node': '{node_id}', 'port': self.DEFAULT_PORT, 'rev': '{commit_hex}'}}"),
        (120, f"    def drain(self, grace_ms: int = 1200):"),
        (121, f"        self.pool.freeze(); return self.pool.pending_count()"),
    ]
    for idx, (ln, txt) in enumerate(code_lines):
        cy = 74 + idx * 24
        if ln == 116:
            d.rectangle((222, cy - 2, W - 2, cy + 18), fill=(68, 26, 32))
        d.text((232, cy), f"{ln:3d}", fill=(100, 116, 139), font=_font(11))
        d.text((266, cy), txt, fill=(226, 232, 240), font=_font(11))

    # Bottom terminal pane (tiny 11px dense logs)
    d.rectangle((220, 450, W, H - 24), fill=(15, 17, 23), outline=(45, 52, 70))
    d.text((232, 458), "TERMINAL  |  powershell  |  1: uvicorn-worker", fill=(148, 163, 184), font=_font(11, True))
    d.line((220, 476, W, 476), fill=(40, 44, 60))
    term_logs = [
        f"08:14:02.114 INFO  booting worker pid={pid_num - 31} node=us-gpu-02 rev=deadbeef port=8000",
        f"08:14:05.882 INFO  attached active shard pid={pid_num} node={node_id} rev={commit_hex} port={port_num}",
        f"08:14:09.003 WARN  wddm headroom low (1.82 GiB free) retry_backoff={retry_ms}ms",
        f"08:14:11.429 ERROR [{err_code}] File \"{active_file}\", line {err_line}, in dispatch: PoolExhausted(pid={pid_num})",
        f"08:14:11.430 INFO  auto-draining pending queue; failed_commit={commit_hex} active_port={port_num}",
    ]
    for i, tl in enumerate(term_logs):
        ty = 486 + i * 24
        col = (248, 113, 113) if "ERROR" in tl else ((251, 191, 36) if "WARN" in tl else (148, 163, 184))
        d.text((232, ty), tl, fill=col, font=_font(11))

    # Status bar
    d.rectangle((0, H - 24, W, H), fill=(29, 78, 216))
    d.text((14, H - 20), f"main*  rev:{commit_hex}   UTF-8   Python 3.12   Port:{port_num}   PID:{pid_num}", fill=(255, 255, 255), font=_font(11))

    out_p = V3_ASSETS_DIR / f"hv_ui01_s{master_seed}_v{variant}.png"
    img.save(out_p)
    return out_p, {
        "active_file": active_file,
        "error_code": err_code,
        "pid": pid_num,
        "port": port_num,
        "commit_hex": commit_hex,
    }


def gen_hv_ui02(master_seed: int, variant: int = 1) -> tuple[Path, dict[str, Any]]:
    """1280x720 desktop settings GUI with shuffled buttons for exact pixel click grounding + badge OCR."""
    V3_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(derive_seed(master_seed, "hv_ui02", variant, "scene"))
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), (241, 245, 249))
    d = ImageDraw.Draw(img)

    # Top header
    d.rectangle((0, 0, W, 56), fill=(15, 23, 42))
    d.text((24, 18), "Local AI Engine Control Center — v4.2", fill=(248, 250, 252), font=_font(16, True))
    badge_val = f"BUILD-{rng.randint(1000, 9999)}"
    d.rectangle((W - 180, 14, W - 24, 42), fill=(30, 64, 175))
    d.text((W - 166, 20), badge_val, fill=(255, 255, 255), font=_font(13, True))

    # Left sidebar
    d.rectangle((0, 56, 240, H), fill=(226, 232, 240), outline=(203, 213, 225))
    for i, nav in enumerate(["Overview", "GPU & VRAM", "KV Cache", "Vision", "Speculative", "MCP Tools"]):
        ny = 84 + i * 48
        if i == 1:
            d.rectangle((12, ny - 6, 228, ny + 30), fill=(255, 255, 255), outline=(59, 130, 246), width=2)
        d.text((28, ny + 4), nav, fill=(15, 23, 42), font=_font(14, i == 1))

    # Main card
    d.rectangle((272, 84, 1240, 680), fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    d.text((304, 110), "Active Engine Profile — RX 7900 XTX (24 GB VRAM)", fill=(15, 23, 42), font=_font(18, True))
    d.text((304, 142), "Select an action button below. Coordinates are in 1280x720 image pixels (origin top-left).", fill=(71, 85, 105), font=_font(12))

    # 6 shuffled action buttons on a 3x2 grid with randomized offsets
    labels = [
        ("Flush KV Cache", (241, 245, 249), (15, 23, 42)),
        ("Export Diagnostics", (241, 245, 249), (15, 23, 42)),
        ("Apply Safe WDDM Cap", (22, 163, 74), (255, 255, 255)),
        ("Restart Vision Worker", (234, 88, 12), (255, 255, 255)),
        ("Verify SHA-256", (37, 99, 235), (255, 255, 255)),
        ("Emergency Stop", (220, 38, 38), (255, 255, 255)),
    ]
    rng.shuffle(labels)
    boxes = {}
    for idx, (lbl, bg, fg) in enumerate(labels):
        row, col = divmod(idx, 3)
        bx0 = 310 + col * 300 + rng.randint(-18, 22)
        by0 = 230 + row * 170 + rng.randint(-20, 35)
        bw, bh = 236, 56
        bx1, by1 = bx0 + bw, by0 + bh
        d.rectangle((bx0, by0, bx1, by1), fill=bg, outline=(100, 116, 139), width=2)
        d.text((bx0 + 20, by0 + 18), lbl, fill=fg, font=_font(14, True))
        boxes[lbl] = [bx0, by0, bx1, by1]

    target_lbl = rng.choice(["Apply Safe WDDM Cap", "Restart Vision Worker", "Verify SHA-256"])
    out_p = V3_ASSETS_DIR / f"hv_ui02_s{master_seed}_v{variant}.png"
    img.save(out_p)
    return out_p, {
        "target_label": target_lbl,
        "bbox": boxes[target_lbl],
        "badge": badge_val,
        "width": W,
        "height": H,
    }
