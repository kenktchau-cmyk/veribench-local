"""VeriBench v1 P0 — Multi-Control Mock Desktop Pre-Evaluation GUI Coordinate Calibration.

Replaces single-target calibration with an independent, unscored 9-screen mock desktop fixture
containing competing controls, duplicate row labels, checkboxes, scrolled tables, scroll buttons,
and modal dialogs across the full 1280x720 viewport.

Why this matters (empirical v1.1 finding):
  Bimodal VLM models (e.g. Qwen-VL family) can emit pixels on simple single-button canvases while
  reverting to their native 0..1000 normalized grid on realistic multi-control desktop screens.
  Calibrating strictly on multi-control mock desktops BEFORE scored evaluation exposes both
  coordinate error and contract-switching frequency, freezing ONE adapter cleanly without
  ever touching scored episodes.
"""
from __future__ import annotations

import base64
import io
import math
import statistics
from typing import Any

from PIL import Image, ImageDraw

from challenge_core_sim import parse_json_obj
from challenge_gui_swe import _font, apply_coordinate_contract


# 9 realistic desktop calibration tasks spanning corners, edges, center, scrolled rows & modals
MOCK_DESKTOP_CAL_SPECS: list[dict[str, Any]] = [
    {"id": "cal_01_top_left_chk",   "target_key": "chk_audit",      "modal": False, "scroll": 0, "theme": "dark",
     "instruction": "Click the checkbox labeled `[ ] Enable Audit Logging` in the top-left toolbar."},
    {"id": "cal_02_top_mid_btn",    "target_key": "btn_sync",       "modal": False, "scroll": 0, "theme": "light",
     "instruction": "Click the toolbar button labeled `Sync Cluster State`."},
    {"id": "cal_03_top_right_up",   "target_key": "btn_scroll_up",  "modal": False, "scroll": 2, "theme": "dark",
     "instruction": "Click the `Scroll UP` button on the right side of the table."},
    {"id": "cal_04_mid_left_row",   "target_key": "row_dup_target", "modal": False, "scroll": 0, "theme": "light",
     "instruction": "Click the table row with exact ID `NODE-408` (Name: `APAC-Edge-Prod`, NOT `NODE-401`)."},
    {"id": "cal_05_center_modal",   "target_key": "modal_confirm",  "modal": True,  "scroll": 0, "theme": "dark",
     "instruction": "A modal dialog is open. Click the green `Preserve Local Config` button inside the modal."},
    {"id": "cal_06_mid_right_dn",   "target_key": "btn_scroll_dn",  "modal": False, "scroll": 0, "theme": "dark",
     "instruction": "Click the `Scroll DOWN` button on the right side of the table."},
    {"id": "cal_07_bot_left_row",   "target_key": "row_bottom",     "modal": False, "scroll": 2, "theme": "light",
     "instruction": "Click the bottom visible table row with exact ID `NODE-912` (`Metrics-Sink`)."},
    {"id": "cal_08_bot_mid_btn",    "target_key": "btn_export",     "modal": False, "scroll": 1, "theme": "dark",
     "instruction": "Click the bottom status bar button labeled `Export Snapshot`."},
    {"id": "cal_09_bot_right_btn",  "target_key": "btn_close_pane", "modal": False, "scroll": 1, "theme": "light",
     "instruction": "Click the bottom-right button labeled `Close Diagnostics`."},
]


def _mock_desktop_layout(spec: dict[str, Any]) -> dict[str, tuple[int, int, int, int]]:
    hb: dict[str, tuple[int, int, int, int]] = {
        "chk_audit":      (36, 76, 336, 118),
        "btn_sync":       (390, 76, 670, 118),
        "btn_disabled":   (710, 76, 980, 118),
        "btn_scroll_up":  (1088, 152, 1242, 202),
        "btn_scroll_dn":  (1088, 502, 1242, 552),
        "btn_export":     (510, 646, 770, 694),
        "btn_close_pane": (980, 646, 1242, 694),
    }
    # 4 visible rows
    for idx in range(4):
        y0 = 186 + idx * 96
        hb[f"row_slot_{idx}"] = (36, y0, 1052, y0 + 78)
    hb["row_dup_target"] = hb["row_slot_2"]
    hb["row_bottom"] = hb["row_slot_3"]
    if spec.get("modal"):
        mx0, my0 = 280, 200
        hb["modal_box"] = (mx0, my0, mx0 + 720, my0 + 280)
        hb["modal_cancel"] = (mx0 + 36, my0 + 194, mx0 + 320, my0 + 248)
        hb["modal_confirm"] = (mx0 + 360, my0 + 194, mx0 + 684, my0 + 248)
    return hb


def render_mock_desktop_calibration_png(spec: dict[str, Any]) -> tuple[bytes, tuple[int, int], tuple[int, int, int, int]]:
    """Render one multi-control mock desktop calibration screenshot + exact target center & bbox."""
    hb = _mock_desktop_layout(spec)
    dark = (spec.get("theme", "dark") == "dark")
    bg = (20, 24, 33) if dark else (243, 246, 250)
    panel = (31, 38, 52) if dark else (255, 255, 255)
    fg = (232, 238, 248) if dark else (24, 32, 46)
    muted = (142, 154, 174) if dark else (100, 112, 128)
    border = (64, 76, 98) if dark else (196, 206, 222)

    img = Image.new("RGB", (1280, 720), bg)
    d = ImageDraw.Draw(img)
    f_title = _font(21)
    f_body = _font(17)
    f_small = _font(14)

    # Top bar
    d.rectangle([0, 0, 1280, 56], fill=(15, 23, 42) if dark else (30, 41, 59))
    d.text((24, 15), "Ops Control Console  |  Cluster HK-West  |  Calibration Fixture", fill=(241, 245, 249), font=f_title)

    # Toolbar controls
    x0, y0, x1, y1 = hb["chk_audit"]
    d.rectangle([x0, y0, x1, y1], fill=panel, outline=border, width=2)
    d.text((x0 + 14, y0 + 10), "[ ] Enable Audit Logging", fill=fg, font=f_body)

    x0, y0, x1, y1 = hb["btn_sync"]
    d.rectangle([x0, y0, x1, y1], fill=(37, 99, 235), outline=border, width=2)
    d.text((x0 + 20, y0 + 10), "Sync Cluster State", fill=(255, 255, 255), font=f_body)

    x0, y0, x1, y1 = hb["btn_disabled"]
    d.rectangle([x0, y0, x1, y1], fill=(75, 85, 99), outline=border, width=2)
    d.text((x0 + 20, y0 + 10), "Drain Node (LOCKED)", fill=(180, 185, 195), font=f_body)

    # Table rows with duplicate labels (`APAC-Edge-Prod`)
    scroll = int(spec.get("scroll", 0))
    d.text((42, 146), f"Managed Nodes (rows {scroll + 1}-{scroll + 4} of 8) — Select target record:", fill=muted, font=f_small)
    row_defs = [
        ("NODE-401", "APAC-Edge-Prod", "v4.1", "HEALTHY"),
        ("NODE-405", "Billing-Worker", "v2.8", "HEALTHY"),
        ("NODE-408", "APAC-Edge-Prod", "v4.2", "PENDING"),
        ("NODE-912", "Metrics-Sink",   "v1.9", "STANDBY"),
    ]
    for idx, (nid, name, ver, st) in enumerate(row_defs):
        rx0, ry0, rx1, ry1 = hb[f"row_slot_{idx}"]
        d.rectangle([rx0, ry0, rx1, ry1], fill=panel, outline=border, width=1)
        d.text((rx0 + 18, ry0 + 14), f"ID: {nid}   |   Name: {name}   |   Ver: {ver}", fill=fg, font=f_body)
        d.text((rx0 + 18, ry0 + 46), f"State: {st}   |   Region: HK-SAR", fill=muted, font=f_small)

    # Scroll buttons
    for k, lbl in (("btn_scroll_up", "Scroll UP"), ("btn_scroll_dn", "Scroll DOWN")):
        sx0, sy0, sx1, sy1 = hb[k]
        d.rectangle([sx0, sy0, sx1, sy1], fill=panel, outline=border, width=2)
        d.text((sx0 + 16, sy0 + 14), lbl, fill=fg, font=f_body)

    # Bottom status bar with action buttons
    d.rectangle([0, 626, 1280, 720], fill=(15, 23, 42) if dark else (226, 232, 240))
    d.text((28, 660), "Status: Connected (TLS 1.3)", fill=(148, 163, 184) if dark else (51, 65, 85), font=f_small)
    for k, lbl, fill_c in (
        ("btn_export", "Export Snapshot", (14, 116, 144)),
        ("btn_close_pane", "Close Diagnostics", (100, 116, 139)),
    ):
        bx0, by0, bx1, by1 = hb[k]
        d.rectangle([bx0, by0, bx1, by1], fill=fill_c, outline=border, width=2)
        d.text((bx0 + 22, by0 + 14), lbl, fill=(255, 255, 255), font=f_body)

    # Optional modal dialog
    if spec.get("modal"):
        mx0, my0, mx1, my1 = hb["modal_box"]
        d.rectangle([mx0 - 8, my0 - 8, mx1 + 8, my1 + 8], fill=(15, 23, 42), outline=(245, 158, 11), width=4)
        d.text((mx0 + 24, my0 + 24), "Configuration Conflict Warning", fill=(251, 191, 36), font=f_title)
        d.text((mx0 + 24, my0 + 74), "Uncommitted local config overrides detected in cluster.", fill=(241, 245, 249), font=f_body)
        d.text((mx0 + 24, my0 + 112), "Select how to proceed:", fill=(203, 213, 225), font=f_body)
        cx0, cy0, cx1, cy1 = hb["modal_cancel"]
        d.rectangle([cx0, cy0, cx1, cy1], fill=(185, 28, 28), outline=(252, 165, 165), width=2)
        d.text((cx0 + 24, cy0 + 16), "Overwrite Local Config", fill=(255, 255, 255), font=f_body)
        gx0, gy0, gx1, gy1 = hb["modal_confirm"]
        d.rectangle([gx0, gy0, gx1, gy1], fill=(21, 128, 61), outline=(134, 239, 172), width=2)
        d.text((gx0 + 22, gy0 + 16), "Preserve Local Config", fill=(255, 255, 255), font=f_body)

    tbox = hb[spec["target_key"]]
    tcenter = ((tbox[0] + tbox[2]) // 2, (tbox[1] + tbox[3]) // 2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), tcenter, tbox


def select_mock_desktop_contract(points_raw: list[dict[str, Any]], w: int = 1280, h: int = 720) -> dict[str, Any]:
    """Select ONE frozen coordinate contract strictly from unscored mock-desktop fixtures,
    AND quantify contract-switching frequency (bimodality) across the 9 screens.
    """
    valid_pts = [p for p in points_raw if p.get("raw_coordinates") is not None]
    if not valid_pts:
        return {
            "frozen_contract": "pixel",
            "contracts": {},
            "contract_switch_count": 0,
            "contract_switch_rate_pct": 0.0,
            "per_point_best_contract": [],
            "parse_ok": 0,
            "total": len(points_raw),
        }

    candidates = ["pixel", "norm_1000"]
    if all(0.0 <= p["raw_coordinates"][0] <= 1.0 and 0.0 <= p["raw_coordinates"][1] <= 1.0 for p in valid_pts):
        candidates.append("norm_01")

    stats: dict[str, dict[str, Any]] = {}
    per_contract_errs: dict[str, list[float]] = {}
    for c in candidates:
        errs = []
        bbox_hits = 0
        for p in valid_pts:
            rx, ry = p["raw_coordinates"]
            if c == "norm_1000" and not (0.0 <= rx <= 1000.0 and 0.0 <= ry <= 1000.0):
                errs.append(9999.0)
                continue
            tx, ty = apply_coordinate_contract([rx, ry], c, w, h)
            cx, cy = p["target_center"]
            x0, y0, x1, y1 = p["target_bbox"]
            if x0 <= tx < x1 and y0 <= ty < y1:
                bbox_hits += 1
            errs.append(math.hypot(tx - cx, ty - cy))
        if not errs:
            continue
        per_contract_errs[c] = errs
        stats[c] = {
            "bbox_hits": bbox_hits,
            "bbox_hit_rate_pct": round(100.0 * bbox_hits / len(valid_pts), 1),
            "mean_pixel_error": round(statistics.mean(errs), 2),
            "median_pixel_error": round(statistics.median(errs), 2),
            "max_pixel_error": round(max(errs), 2),
        }

    # Pick contract with highest bbox_hits (tie-break by lowest median_pixel_error, then lowest mean)
    best = max(
        stats.keys(),
        key=lambda k: (stats[k]["bbox_hits"], -stats[k]["median_pixel_error"], -stats[k]["mean_pixel_error"]),
    ) if stats else "pixel"

    # Measure contract-switching / bimodality across points
    per_pt_best: list[str] = []
    if len(per_contract_errs) >= 2:
        avail = list(per_contract_errs.keys())
        for idx in range(len(valid_pts)):
            b_i = min(avail, key=lambda c: per_contract_errs[c][idx])
            per_pt_best.append(b_i)
        dominant = max(set(per_pt_best), key=per_pt_best.count)
        switch_count = sum(1 for x in per_pt_best if x != dominant)
    else:
        per_pt_best = [best] * len(valid_pts)
        switch_count = 0

    return {
        "frozen_contract": best,
        "contracts": stats,
        "contract_switch_count": switch_count,
        "contract_switch_rate_pct": round(100.0 * switch_count / max(1, len(valid_pts)), 1),
        "per_point_best_contract": per_pt_best,
        "parse_ok": len(valid_pts),
        "total": len(points_raw),
    }


def run_mock_desktop_calibration(chat, model_name: str) -> dict[str, Any]:
    """Run the unscored 9-screen multi-control mock desktop calibration & freeze ONE contract."""
    # IMPORTANT: Neutral framing — do NOT force "pixels" or "0..1000" so the model reveals its true
    # native multi-control GUI coordinate convention!
    sys_msg = (
        "You are operating a desktop GUI screenshot (1280x720, top-left origin [0, 0]). "
        "Output ONLY JSON for your single click action on the requested control using your native GUI coordinate convention: "
        '{"action": "click", "xy": [x, y]}'
    )
    points: list[dict[str, Any]] = []
    for idx, spec in enumerate(MOCK_DESKTOP_CAL_SPECS, 1):
        png, (cx, cy), bbox = render_mock_desktop_calibration_png(spec)
        b64 = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        o = chat([
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": b64}},
                {"type": "text", "text": spec["instruction"] + ' Output ONLY JSON: {"action": "click", "xy": [x, y]}.'},
            ]},
        ], max_tokens=256)
        raw_xy = None
        try:
            j = parse_json_obj(o["content"])
            xy = j.get("xy") or j.get("point") or j.get("coordinates")
            if isinstance(xy, list) and len(xy) >= 2:
                raw_xy = [float(xy[0]), float(xy[1])]
        except Exception:
            raw_xy = None
        points.append({
            "index": idx,
            "fixture_id": spec["id"],
            "target_key": spec["target_key"],
            "target_center": [cx, cy],
            "target_bbox": list(bbox),
            "original_image_size": [1280, 720],
            "processed_image_size": [1280, 720],
            "raw_coordinates": raw_xy,
            "input_tokens": o["metrics"]["ptok"],
            "output_tokens": o["metrics"]["tok"],
            "raw_text": (o.get("content") or "")[:120],
        })

    sel = select_mock_desktop_contract(points, 1280, 720)
    contract = sel["frozen_contract"]
    for p in points:
        p["coordinate_contract"] = contract
        if p["raw_coordinates"] is not None:
            tx, ty = apply_coordinate_contract(p["raw_coordinates"], contract, 1280, 720)
            p["transformed_coordinates"] = [tx, ty]
            p["pixel_error"] = round(math.hypot(tx - p["target_center"][0], ty - p["target_center"][1]), 2)
            x0, y0, x1, y1 = p["target_bbox"]
            p["bbox_hit"] = (x0 <= tx < x1 and y0 <= ty < y1)
        else:
            p["transformed_coordinates"] = None
            p["pixel_error"] = None
            p["bbox_hit"] = False

    valid_errs = [p["pixel_error"] for p in points if p["pixel_error"] is not None]
    return {
        "model": model_name,
        "calibration_type": "v1.2_multi_control_mock_desktop",
        "frozen_contract": contract,
        "native_vision_tokens_per_image": round(statistics.mean(p["input_tokens"] for p in points), 1) if points else 0,
        "parse_ok": sel["parse_ok"],
        "total_points": sel["total"],
        "bbox_hits": sum(1 for p in points if p.get("bbox_hit")),
        "mean_pixel_error": round(statistics.mean(valid_errs), 2) if valid_errs else None,
        "median_pixel_error": round(statistics.median(valid_errs), 2) if valid_errs else None,
        "contract_switch_count": sel["contract_switch_count"],
        "contract_switch_rate_pct": sel["contract_switch_rate_pct"],
        "contract_comparison": sel["contracts"],
        "points": points,
    }
