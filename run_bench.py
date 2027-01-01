"""VeriBench v1: Modular 80-Question Trilingual, Difficulty-Weighted, Offline-Capable Local LLM Benchmark.

Features:
  - Standard Track (`--tier standard`, 50q) + Core Anti-Saturation Track (`--tier v1_core`, 30q) = 80 total tasks
  - Difficulty-Weighted Scoring (`--weights standard:1,hard:2,expert:3`) with per-tier/category/task Weight Share %
  - Trilingual (`--lang en | zh-cn | zh-hk`) + 100% offline deterministic `--seed` generation (zero LLM-as-a-Judge)
  - Covers Code/SQL, Math, 32K-500K LongCtx, Vision/4-Frame Video, IDE OCR & GUI Grounding, Agent, Repo SWE,
    Multi-Turn, Subagent, Human-Written Natural Prompts (`human_prompt`), and Everyday MCP / Local Tools (`mcp_tools`)
  - `lcz.me` topic/2303 Standard Hardware & Engine Manifest + 95% Wilson CI + Saturation Diagnostics
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.request

from generate_hard_vision_assets import ensure_hard_vision_assets
from generate_vision_assets import ensure_assets
from tasks_bank import CATEGORIES, TASK_BANK, get_categories, get_task_bank, has_cjk, has_sc, has_tc
from tasks_v1_human_mcp import HUMAN_PROMPT_TASKS, MCP_TOOL_TASKS
from tasks_v3_hard_expert import V3_HARD_EXPERT_TASKS
from tasks_v3_subagent import SUBAGENT_TASKS
from web_fixtures import fixture_web_search

CORE_ALL_TASKS = V3_HARD_EXPERT_TASKS + SUBAGENT_TASKS + HUMAN_PROMPT_TASKS + MCP_TOOL_TASKS
V3_ALL_TASKS = CORE_ALL_TASKS  # backwards-compatible alias
CORE_CATEGORIES = {
    **CATEGORIES,
    "subagent": "Multi-Agent Coordinator Delegation, Counterfactual Verification & Package Merge (SA-01..03)",
    "human_prompt": "Human-Written Natural Prompts (Casual Typos, Messy Group Chat & 4-Turn Scope Creep)",
    "mcp_tools": "Everyday MCP & Local Tools (Multi-Server Chain, Error Recovery, Prompt-Injection Defense, Office/Git/Browser MCP)",
}
V3_CATEGORIES = CORE_CATEGORIES

DEFAULT_TIER_WEIGHTS = {"standard": 1.0, "hard": 2.0, "expert": 3.0}


def parse_tier_weights(spec: str | None) -> dict[str, float]:
    out = dict(DEFAULT_TIER_WEIGHTS)
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        k = k.strip().lower()
        if k in out:
            val = float(v.strip())
            if val <= 0:
                raise ValueError(f"Weight for {k} must be > 0, got {val}")
            out[k] = val
    return out


def compute_weighted_scoring(results: list[dict], weights: dict[str, float]) -> dict:
    total_w = 0.0
    for r in results:
        tier = str(r.get("tier") or "standard").lower()
        total_w += float(weights.get(tier, 1.0))
    total_w = max(total_w, 1e-9)

    earned_w = 0.0
    tot_p = 0
    tot_n = 0
    by_tier: dict[str, dict] = {}
    for r in results:
        tier = str(r.get("tier") or "standard").lower()
        w = float(weights.get(tier, 1.0))
        p = int(r["summary"]["passed"])
        n = int(r["summary"]["total"])
        frac = (p / n) if n > 0 else 0.0
        ew = w * frac
        r["tier"] = tier
        r["weight"] = w
        r["weight_share_pct"] = round(100.0 * w / total_w, 2)
        r["weighted_earned"] = round(ew, 4)
        earned_w += ew
        tot_p += p
        tot_n += n
        bt = by_tier.setdefault(tier, {
            "weight_per_task": w, "tasks": 0, "tier_weight": 0.0,
            "raw_passed": 0, "raw_total": 0, "earned_weight": 0.0,
        })
        bt["tasks"] += 1
        bt["tier_weight"] += w
        bt["raw_passed"] += p
        bt["raw_total"] += n
        bt["earned_weight"] += ew

    for tier, bt in by_tier.items():
        bt["share_pct"] = round(100.0 * bt["tier_weight"] / total_w, 1)
        bt["earned_share_pct"] = round(100.0 * bt["earned_weight"] / total_w, 1)
        bt["tier_acc_pct"] = round(100.0 * bt["raw_passed"] / max(1, bt["raw_total"]), 1)
        bt["tier_weight"] = round(bt["tier_weight"], 2)
        bt["earned_weight"] = round(bt["earned_weight"], 2)

    return {
        "weights": dict(weights),
        "total_weight": round(total_w, 2),
        "earned_weight": round(earned_w, 2),
        "weighted_score_pct": round(100.0 * earned_w / total_w, 1),
        "raw_passed": tot_p,
        "raw_total": tot_n,
        "raw_accuracy_pct": round(100.0 * tot_p / max(1, tot_n), 1),
        "by_tier": by_tier,
    }

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def _live_web_search(query: str) -> dict:
    env_py = os.environ.get("LCZ_SEARCH_PYTHON", "")
    env_wk = os.environ.get("LCZ_SEARCH_WORKER", "")
    candidates = []
    if env_py and env_wk:
        candidates.append((Path(env_py), Path(env_wk)))
    candidates.append((ROOT.parent / "Strata-data" / "web-search" / ".venv" / "Scripts" / "python.exe", ROOT.parent / "Muse15-local" / "search_worker.py"))
    for worker_py, worker_js in candidates:
        if worker_py.is_file() and worker_js.is_file():
            p = subprocess.run(
                [str(worker_py), str(worker_js)],
                input=json.dumps({"kind": "web", "query": query, "max_results": 4}, ensure_ascii=False),
                capture_output=True, text=True, encoding="utf-8", timeout=45,
            )
            try:
                return json.loads(p.stdout)
            except Exception:
                return {"error": p.stderr or p.stdout}
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        res = list(DDGS().text(query, max_results=4))
        return {"sources": [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in res]}
    except Exception as e:
        return {"error": f"No live web search backend available (install `pip install ddgs`): {e}"}


def _discover_model(base_url: str, api_key: str) -> str:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read().decode("utf-8", "replace"))
    items = data.get("data") or []
    if items:
        return str(items[0]["id"])
    raise RuntimeError("No models returned by /v1/models; pass --model explicitly.")


def _make_tokenize_fn(base_url: str, api_key: str):
    root_url = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    def _tok(text: str) -> int:
        req = urllib.request.Request(
            root_url + "/tokenize",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        toks = d.get("tokens")
        return len(toks) if isinstance(toks, list) else int(d.get("count", 0))
    return _tok


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1))


def make_chat_client(base_url: str, model_id: str, api_key: str, effort: str, typo_effort: str, temp: float, max_tokens: int, use_ctk: bool, default_timeout: int = 300):
    def chat(messages, *, tools=None, max_tokens_override=None, timeout=None, is_typo=False, **kwargs):
        eff = typo_effort if (is_typo and typo_effort) else effort
        req_timeout = int(timeout) if timeout is not None else int(default_timeout)
        if max_tokens_override is not None:
            mtok = int(max_tokens_override)
        elif kwargs.get("max_tokens") is not None:
            mtok = max(int(kwargs["max_tokens"]), int(max_tokens))
        else:
            mtok = int(max_tokens)
        payload = {
            "model": model_id,
            "messages": messages,
            "max_tokens": int(mtok),
            "temperature": temp,
            "top_p": 0.95,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if eff and eff != "default":
            payload["reasoning_effort"] = eff
            if use_ctk:
                payload["chat_template_kwargs"] = {"reasoning_effort": eff}
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        t0 = time.time()
        t_first = None
        chunks, rchunks = [], []
        tc_map = {}
        usage, timings = {}, {}
        with urllib.request.urlopen(req, timeout=req_timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                p = line[5:].strip()
                if p == "[DONE]":
                    break
                try:
                    obj = json.loads(p)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                ch = obj.get("choices") or []
                if ch:
                    d = ch[0].get("delta") or {}
                    c = d.get("content") or ""
                    rc = d.get("reasoning_content") or d.get("reasoning") or ""
                    tcs = d.get("tool_calls") or []
                    if (c or rc or tcs) and t_first is None:
                        t_first = time.time()
                    if c:
                        chunks.append(c)
                    if rc:
                        rchunks.append(rc)
                    for tc in tcs:
                        idx = tc.get("index", 0)
                        ent = tc_map.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments": ""})
                        if tc.get("id"):
                            ent["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            ent["name"] += fn["name"]
                        if fn.get("arguments"):
                            ent["arguments"] += fn["arguments"]
        t_end = time.time()
        ttft = (t_first - t0) if t_first else (t_end - t0)
        gen_s = max(0.001, t_end - (t_first or t0))
        ptok = timings.get("prompt_n") or usage.get("prompt_tokens", 0)
        ctok = timings.get("predicted_n") or usage.get("completion_tokens", 0)
        tg = round(timings.get("predicted_per_second") or (ctok / gen_s), 1)
        pp = round(timings.get("prompt_per_second") or (ptok / max(0.001, ttft)), 1)
        return {
            "content": "".join(chunks),
            "reasoning": "".join(rchunks),
            "tool_calls": [tc_map[k] for k in sorted(tc_map)],
            "metrics": {
                "wall_s": round(t_end - t0, 2),
                "ttft_s": round(ttft, 2),
                "ptok": int(ptok),
                "tok": int(ctok),
                "tg": tg,
                "pp_tps": pp,
            },
        }
    return chat


def select_tasks(types_arg: str, per_type: int, total_count: int | None, lang: str = "zh-cn", tier: str = "standard") -> list[dict]:
    if tier in ("v1_core", "v3_core", "hard", "expert"):
        pool = [t for t in CORE_ALL_TASKS if (tier in ("v1_core", "v3_core") or t.get("tier") == tier)]
        cats = CORE_CATEGORIES
    else:
        pool = get_task_bank(lang)
        cats = get_categories(lang)
    if types_arg.strip().lower() == "all":
        chosen_types = list(cats.keys())
    else:
        raw_types = [t.strip() for t in types_arg.split(",") if t.strip()]
        chosen_types = ["typo_hk" if t == "typo_asr" else t for t in raw_types]
        bad = [t for t in chosen_types if t not in cats]
        if bad:
            raise ValueError(f"Unknown task types: {bad}. Valid: {list(cats.keys())}")
    picked = []
    for t in chosen_types:
        group = [x for x in pool if x["type"] == t][:per_type]
        picked.extend(group)
    if total_count is not None and total_count > 0:
        picked = picked[:total_count]
    return picked


def summarize_trials(trials: list[dict]) -> dict:
    tgs = [r["tg"] for r in trials if r.get("tg", 0) > 0]
    pps = [r["pp_tps"] for r in trials if r.get("pp_tps", 0) > 0]
    ws = [r["wall_s"] for r in trials]
    toks = [r["tok"] for r in trials]
    passed = sum(1 for r in trials if r.get("pass"))
    n = len(trials)
    out = {
        "passed": passed,
        "total": n,
        "pass_rate": f"{passed}/{n}",
        "all_pass": (passed == n and n > 0),
        "all_fail": (passed == 0 and n > 0),
        "tg_mean": round(statistics.mean(tgs), 1) if tgs else 0.0,
        "tg_sd": round(statistics.stdev(tgs), 1) if len(tgs) > 1 else 0.0,
        "pp_mean": round(statistics.mean(pps), 1) if pps else 0.0,
        "wall_mean": round(statistics.mean(ws), 2) if ws else 0.0,
        "wall_sd": round(statistics.stdev(ws), 2) if len(ws) > 1 else 0.0,
        "tok_mean": int(round(statistics.mean(toks))) if toks else 0,
        "trials": trials,
    }
    decomps = [r["typo_decomp"] for r in trials if isinstance(r.get("typo_decomp"), dict)]
    if decomps:
        out["typo_decomp_rate"] = {
            "sem": round(100.0 * sum(1 for d in decomps if d.get("sem")) / len(decomps), 1),
            "preserve": round(100.0 * sum(1 for d in decomps if d.get("preserve")) / len(decomps), 1),
            "purity": round(100.0 * sum(1 for d in decomps if d.get("purity")) / len(decomps), 1),
        }
    return out


def render_lcz_markdown(report: dict) -> str:
    meta = report["meta"]
    hw = meta.get("hw", {})
    lang = meta.get("lang", "zh-cn")
    cats = V3_CATEGORIES if meta.get("tier") != "standard" else get_categories(lang)
    is_en = (lang == "en")
    scoring = report.get("scoring") or compute_weighted_scoring(report["results"], DEFAULT_TIER_WEIGHTS)
    ws_str = "/".join(f"{k}:{v:g}" for k, v in scoring["weights"].items())

    lines = [
        f"> **VeriBench v1 Execution-Verified Report (`lang={lang}`, `web={meta.get('web_mode','fixture')}`, `seed={meta.get('seed',42)}`)**" if is_en else
        f"> **VeriBench v1 自动执行核验报告（`lang={lang}`｜`web={meta.get('web_mode','fixture')}`｜`seed={meta.get('seed',42)}`）**",
        f"> - **Timestamp / Model**: {meta['timestamp']} ｜ `{meta['model']}` ｜ `{meta['base_url']}`",
        f"> - **Sampling**: `effort={meta['effort']}` (`typo={meta['typo_effort']}`) ｜ `temp={meta['temp']}` ｜ `max_tokens={meta['max_tokens']}` ｜ `longctx={meta['longctx_tokens']}`",
        f"> - **Scale**: {meta['num_tasks']} tasks × **{meta['repeats']} independent trials** = **{meta['total_runs']} runs** (per-trial `[Trial #r]` prefix)",
        f"> - **Headline Score**: **Difficulty-Weighted `{scoring['weighted_score_pct']:.1f}%`** (`{scoring['earned_weight']}/{scoring['total_weight']}` pts, weights `{ws_str}`) ｜ Raw Accuracy **`{scoring['raw_accuracy_pct']:.1f}%`** (`{scoring['raw_passed']}/{scoring['raw_total']}`)" if is_en else
        f"> - **总评成绩**：**难度加权总分 `{scoring['weighted_score_pct']:.1f}%`**（`{scoring['earned_weight']}/{scoring['total_weight']}` 分，权重 `{ws_str}`）｜ 原始通过率 **`{scoring['raw_accuracy_pct']:.1f}%`**（`{scoring['raw_passed']}/{scoring['raw_total']}`）",
        "",
        "### Hardware & Engine Manifest (`lcz.me` topic/2303 Standard)" if is_en else "### 一、标准硬件与引擎 Manifest（对齐 `lcz.me` 置顶 `topic/2303`）",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| OS / Python | `{hw.get('os', 'N/A')}` / `{hw.get('python', 'N/A')}` |",
        f"| GPU / VRAM | `{hw.get('gpu', 'unspecified')}` (`{hw.get('vram', 'unspecified')}`) |",
        f"| Engine & Version | `{hw.get('engine', 'unspecified')}` |",
        f"| Model & Quant | `{meta['model']}` (`{hw.get('quant', 'unspecified')}`) |",
        f"| KV Cache / Context | `{hw.get('kv', 'unspecified')}` / `{hw.get('ctx', 'unspecified')}` |",
        f"| Speculative Decoding | `{hw.get('spec', 'unspecified')}` |",
        "",
        "### Difficulty Tier Weight Distribution (Score Share %)" if is_en else "### 二、题目难度权重与占分百分比",
        "",
        "| Difficulty Tier | Weight / Task | Tasks | Weight Share (%) | Raw Pass | Tier Accuracy | Weighted Earned (%) |" if is_en else
        "| 难度等级 | 单题权重 | 题数 | 占总分百分比 (%) | 原始通过 | 该档准确率 | 实得加权占分 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tk in ("standard", "hard", "expert"):
        if tk in scoring["by_tier"]:
            bt = scoring["by_tier"][tk]
            lines.append(
                f"| `{tk}` | `×{bt['weight_per_task']:g}` | {bt['tasks']} | **{bt['share_pct']:.1f}%** | "
                f"{bt['raw_passed']}/{bt['raw_total']} | {bt['tier_acc_pct']:.1f}% | **{bt['earned_share_pct']:.1f}%** / {bt['share_pct']:.1f}% |"
            )
    lines += [
        f"| **TOTAL** | — | {meta['num_tasks']} | **100.0%** | **{scoring['raw_passed']}/{scoring['raw_total']}** | **{scoring['raw_accuracy_pct']:.1f}%** | **{scoring['weighted_score_pct']:.1f}%** |",
        "",
        "### Three-Layer Category Summary (Weighted Share + Capability + Repeatability + Systems)" if is_en else "### 三、三层能力汇总（占分权重 + 准确率/95% CI + 一致率 + 效能 PP・TG）",
        "",
        "| Category | Share % | Trials Passed | Accuracy (95% Wilson CI) | Weighted Pts | All-Pass | Avg PP | Avg TG | Avg Wall | Avg Tok | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    by_type: dict[str, list[dict]] = {}
    for row in report["results"]:
        by_type.setdefault(row["type"], []).append(row)

    tot_p = tot_n = tot_ap = tot_tasks = 0
    typo_decomps = []
    for tp, rows in by_type.items():
        p = sum(r["summary"]["passed"] for r in rows)
        n = sum(r["summary"]["total"] for r in rows)
        ap = sum(1 for r in rows if r["summary"].get("all_pass"))
        tot_p += p; tot_n += n; tot_ap += ap; tot_tasks += len(rows)
        cat_share = sum(float(r.get("weight_share_pct", 0.0)) for r in rows)
        cat_ew = sum(float(r.get("weighted_earned", 0.0)) for r in rows)
        cat_w = sum(float(r.get("weight", 1.0)) for r in rows)
        tgs = [r["summary"]["tg_mean"] for r in rows if r["summary"]["tg_mean"] > 0]
        pps = [r["summary"]["pp_mean"] for r in rows if r["summary"].get("pp_mean", 0) > 0]
        ws = [r["summary"]["wall_mean"] for r in rows]
        toks = [r["summary"]["tok_mean"] for r in rows]
        lo, hi = _wilson_ci(p, n)
        pct = 100.0 * p / max(1, n)
        sat = "SATURATED (100%)" if p == n and n > 0 else ("DISCRIMINATING" if pct >= 55.0 else "HARD (<55%)")
        pp_str = f"{statistics.mean(pps):.1f}" if pps else "—"
        lines.append(
            f"| `{tp}` ({cats.get(tp, tp)[:14]}) | **{cat_share:.1f}%** | **{p}/{n}** | **{pct:.1f}%** `[{lo}-{hi}%]` | "
            f"`{cat_ew:.1f}/{cat_w:.1f}` | **{ap}/{len(rows)}** | {pp_str} | {(statistics.mean(tgs) if tgs else 0):.1f} | "
            f"{(statistics.mean(ws) if ws else 0):.2f}s | {int(statistics.mean(toks) if toks else 0)} | `{sat}` |"
        )
        for r in rows:
            if "typo_decomp_rate" in r["summary"]:
                typo_decomps.append(r["summary"]["typo_decomp_rate"])

    t_lo, t_hi = _wilson_ci(tot_p, tot_n)
    lines.append(
        f"| **TOTAL** | **100.0%** | **{tot_p}/{tot_n}** | **{(100.0 * tot_p / max(1, tot_n)):.1f}%** `[{t_lo}-{t_hi}%]` | "
        f"**`{scoring['earned_weight']}/{scoring['total_weight']}` ({scoring['weighted_score_pct']:.1f}%)** | **{tot_ap}/{tot_tasks}** | — | — | — | — | — |"
    )

    if typo_decomps:
        sem_m = statistics.mean(d["sem"] for d in typo_decomps)
        pres_m = statistics.mean(d["preserve"] for d in typo_decomps)
        pure_m = statistics.mean(d["purity"] for d in typo_decomps)
        lines += [
            "",
            f"> **`typo_hk` 3-Metric Decomposition**: Semantic Correction **`{sem_m:.1f}%`** ｜ CLI/Code Preservation **`{pres_m:.1f}%`** ｜ Language Purity **`{pure_m:.1f}%`**",
        ]

    lines += [
        "",
        "### Per-Task Statistical Breakdown (Difficulty Share + Mean ± SD)" if is_en else "### 四、逐题统计明细（难度占分 + 均值 ± 标准差）",
        "",
        "| ID | Tier | Share % | Category | Task | Pass | TG (tok/s) | Wall (s) | Avg Tok | Diagnostic Note |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for r in report["results"]:
        s = r["summary"]
        note = r["summary"]["trials"][-1].get("note", "") if r["summary"]["trials"] else ""
        lines.append(
            f"| `{r['id']}` | `{r.get('tier','standard')}` | {r.get('weight_share_pct',0.0):.1f}% | `{r['type']}` | {r['title']} | **{s['pass_rate']}** | "
            f"`{s['tg_mean']}±{s['tg_sd']}` | `{s['wall_mean']}±{s['wall_sd']}s` | {s['tok_mean']} | {str(note)[:55]} |"
        )
    return "\n".join(lines) + "\n"


def interactive_wizard(args):
    lang_in = input(f"\n0) Language / 选择语言 (en = English, zh-cn = 简体中文普通话版, zh-hk = 香港粵英繁體版) [{args.lang}]: ").strip().lower()
    if lang_in in ("en", "zh-cn", "zh-hk"):
        args.lang = lang_in
    cats = get_categories(args.lang)
    print(f"\n=== VeriBench v1 Interactive Wizard (10 Categories / 50 Tasks | lang={args.lang}) ===")
    for k, desc in cats.items():
        print(f"  - {k:11s} : {desc}")
    t_in = input(f"\n1) Categories ('all' or comma-separated) [{args.types}]: ").strip()
    p_in = input(f"2) Questions per category (1-5) [{args.per_type}]: ").strip()
    c_in = input("3) Max total questions cap (Enter for no cap) [all]: ").strip()
    r_in = input(f"4) Independent repeats per question [{args.repeats}]: ").strip()
    u_in = input(f"5) OpenAI API Base URL [{args.base_url}]: ").strip()
    e_in = input(f"6) reasoning_effort (none/low/medium/high/xhigh) [{args.effort}]: ").strip()
    te_in = input(f"7) Dedicated effort for typo_hk (Enter to match main) [{args.typo_effort}]: ").strip()
    w_in = input(f"8) Web search mode (fixture = offline deterministic, live = real internet) [{args.web_mode}]: ").strip().lower()
    s_in = input(f"9) Parameterized problem seed (42 = official baseline, any int = unseen variant) [{args.seed}]: ").strip()
    l_in = input(f"10) longctx target tokens (32000/115000/500000) [{args.longctx_tokens}]: ").strip() if ("longctx" in (t_in or args.types) or (t_in or args.types) == "all") else ""
    if t_in: args.types = t_in
    if p_in.isdigit(): args.per_type = max(1, min(5, int(p_in)))
    if c_in.isdigit(): args.count = int(c_in)
    if r_in.isdigit(): args.repeats = max(1, min(10, int(r_in)))
    if u_in: args.base_url = u_in
    if e_in: args.effort = e_in
    if te_in: args.typo_effort = te_in
    if w_in in ("fixture", "live"): args.web_mode = w_in
    if s_in.isdigit(): args.seed = int(s_in)
    if l_in and l_in.isdigit(): args.longctx_tokens = int(l_in)
    return args


def main() -> int:
    ap = argparse.ArgumentParser(description="VeriBench v1: Modular Trilingual, Difficulty-Weighted Local LLM Benchmark (Standard 50q + Core 30q w/ MCP & Human Prompts)")
    ap.add_argument("--tier", choices=["standard", "hard", "expert", "v1_core", "v3_core"], default="v1_core", help="v1_core (30q Hard+Expert+GUI+Subagent+HumanPrompt+MCP) | standard (50q) | hard | expert")
    ap.add_argument("--weights", default="standard:1,hard:2,expert:3", help="Difficulty weight ratio (default: standard:1,hard:2,expert:3)")
    ap.add_argument("--lang", choices=["en", "zh-cn", "zh-hk"], default="zh-cn", help="Suite language: en | zh-cn | zh-hk")
    ap.add_argument("--web-mode", choices=["fixture", "live"], default="fixture", help="Web tasks backend: fixture (deterministic offline) or live (ddgs)")
    ap.add_argument("--seed", type=int, default=42, help="Parameterized task seed (42=official baseline; any other int generates unseen numbers offline)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8084/v1", help="OpenAI-compatible API base URL")
    ap.add_argument("--api-key", default="local-bench", help="API key (if required)")
    ap.add_argument("--model", default="auto", help="Model ID or 'auto' to read /v1/models")
    ap.add_argument("--types", default="all", help="Comma-separated types or 'all': " + ",".join(CORE_CATEGORIES.keys()))
    ap.add_argument("--per-type", type=int, default=6, help="Number of questions per category (1..10, default: 6)")
    ap.add_argument("--count", type=int, default=None, help="Optional max total questions")
    ap.add_argument("--repeats", type=int, default=3, help="Independent trials per question (default: 3)")
    ap.add_argument("--effort", default="low", help="reasoning_effort: none|low|medium|high|xhigh|default")
    ap.add_argument("--typo-effort", default="medium", help="Override effort for typo_hk tasks (default: medium)")
    ap.add_argument("--temp", type=float, default=0.2, help="Sampling temperature (use 0.6 for Qwen4 thinking)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Max tokens per completion")
    ap.add_argument("--timeout", type=int, default=300, help="HTTP read timeout per completion in seconds (default: 300)")
    ap.add_argument("--longctx-tokens", type=int, default=32000, help="Target prompt tokens for longctx tasks")
    ap.add_argument("--llama-ctk", action="store_true", help="Also send chat_template_kwargs.reasoning_effort (for llama.cpp)")
    # Standard topic/2303 Hardware & Engine Manifest metadata
    ap.add_argument("--hw-gpu", default="unspecified", help="GPU label for report manifest (e.g. 'RX 7900 XTX')")
    ap.add_argument("--hw-vram", default="unspecified", help="VRAM size (e.g. '24 GB')")
    ap.add_argument("--hw-engine", default="unspecified", help="Engine & commit (e.g. 'Radiance 2.10.1 ROCm 10.1.0')")
    ap.add_argument("--hw-quant", default="unspecified", help="Quantization (e.g. 'IQ4R-V4-DF2')")
    ap.add_argument("--hw-kv", default="unspecified", help="KV cache dtype (e.g. 'i8' or 'f16')")
    ap.add_argument("--hw-ctx", default="unspecified", help="Configured server context length (e.g. '160K' or '128K')")
    ap.add_argument("--hw-spec", default="unspecified", help="Speculative decoding config (e.g. 'DFlash2 n_max=4')")
    ap.add_argument("--interactive", action="store_true", help="Launch interactive selection wizard")
    ap.add_argument("--list", action="store_true", help="List all 50 tasks and exit")
    ap.add_argument("--dry-run", action="store_true", help="Generate PNG assets, validate plan & exit without calling LLM")
    args = ap.parse_args()

    weights = parse_tier_weights(args.weights)

    if args.list:
        if args.tier != "standard":
            bank = [t for t in CORE_ALL_TASKS if (args.tier in ("v1_core", "v3_core") or t.get("tier") == args.tier)]
            tot_w = sum(weights.get(t.get("tier", "standard"), 1.0) for t in bank)
            print(f"VeriBench v1 Tier={args.tier} Catalog ({len(bank)} procedural tasks | seed={args.seed} | weights={args.weights}):\n")
            for t in bank:
                tw = weights.get(t.get("tier", "standard"), 1.0)
                print(f"  - [{t['type']:12s} | {t.get('tier','standard'):8s} | {100.0*tw/tot_w:4.1f}%] {t['id']}: {t['title']}")
            return 0
        cats = get_categories(args.lang)
        bank = get_task_bank(args.lang)
        print(f"VeriBench v1 Standard Catalog ({len(bank)} tasks across {len(cats)} categories | lang={args.lang} | seed={args.seed}):\n")
        for tp, desc in cats.items():
            print(f"[{tp}] {desc}")
            for t in [x for x in bank if x["type"] == tp]:
                print(f"  - {t['id']}: {t['title']}")
            print()
        return 0

    if args.interactive:
        args = interactive_wizard(args)

    tasks = select_tasks(args.types, max(1, min(10, args.per_type)), args.count, lang=args.lang, tier=args.tier)
    assets = ensure_assets()
    hard_assets = ensure_hard_vision_assets()

    print(f"\n[VeriBench v1 | tier={args.tier} | lang={args.lang} | web={args.web_mode} | seed={args.seed}] Selected {len(tasks)} tasks x {args.repeats} repeats = {len(tasks) * args.repeats} runs")
    print(f"  Types: {args.types} | per_type={args.per_type} | weights={args.weights} | effort={args.effort} (typo={args.typo_effort}) | longctx={args.longctx_tokens}")
    print(f"  Vision + 4-Frame Video PNG assets ready: {len(assets)} basic + 12 hard/video in {assets['gpu_safe'].parent}")
    if args.dry_run:
        tot_w = sum(weights.get(t.get("tier", "standard"), 1.0) for t in tasks)
        for i, t in enumerate(tasks, 1):
            tier_i = t.get("tier", "standard")
            sh = 100.0 * weights.get(tier_i, 1.0) / max(tot_w, 1e-9)
            print(f"  {i:02d}. [{t['type']:11s} | {tier_i:8s} | {sh:4.1f}%] {t['id']} — {t['title']}")
        print("\n[DRY-RUN OK] All selected tasks & vision/video assets verified.")
        return 0

    model_id = _discover_model(args.base_url, args.api_key) if args.model == "auto" else args.model
    print(f"  Target: {args.base_url} | Model: {model_id}\n", flush=True)

    chat = make_chat_client(args.base_url, model_id, args.api_key, args.effort, args.typo_effort, args.temp, args.max_tokens, args.llama_ctk, default_timeout=args.timeout)
    lang_check = has_cjk if args.lang == "en" else (has_tc if args.lang == "zh-cn" else has_sc)
    web_fn = fixture_web_search if args.web_mode == "fixture" else _live_web_search
    ctx = {
        "lang": args.lang,
        "seed": args.seed,
        "lang_check_fn": lang_check,
        "assets": assets,
        "hard_assets": hard_assets,
        "longctx_tokens": args.longctx_tokens,
        "web_search_fn": web_fn,
        "tokenize_fn": _make_tokenize_fn(args.base_url, args.api_key),
    }

    try:
        chat([{"role": "user", "content": "OK"}], max_tokens_override=16, timeout=60)
    except Exception:
        pass

    results = []
    for idx, t in enumerate(tasks, 1):
        trials = []
        print(f"[{idx}/{len(tasks)}] {t['id']} ({t['type']}) — {t['title']}", flush=True)
        for r_idx in range(1, args.repeats + 1):
            try:
                res = t["fn"](chat, ctx, r_idx)
            except Exception as exc:
                res = {"pass": False, "note": f"ERR: {exc}", "tg": 0.0, "wall_s": 0.0, "tok": 0, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}
            trials.append(res)
            print(f"    Trial {r_idx}/{args.repeats}: pass={res['pass']} tg={res.get('tg',0)} t/s wall={res.get('wall_s',0)}s tok={res.get('tok',0)} ({res.get('note','')})", flush=True)
        s = summarize_trials(trials)
        results.append({"id": t["id"], "type": t["type"], "tier": t.get("tier", "standard"), "title": t["title"], "summary": s})
        print(f"  => {t['id']} Summary: {s['pass_rate']} | TG {s['tg_mean']}±{s['tg_sd']} t/s | Wall {s['wall_mean']}±{s['wall_sd']}s\n", flush=True)

    scoring = compute_weighted_scoring(results, weights)
    print(f"=== WEIGHTED SCORE: {scoring['weighted_score_pct']:.1f}% ({scoring['earned_weight']}/{scoring['total_weight']} pts) | RAW: {scoring['raw_passed']}/{scoring['raw_total']} ({scoring['raw_accuracy_pct']:.1f}%) ===", flush=True)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)[:48]
    report = {
        "meta": {
            "version": "1.0",
            "tier": args.tier,
            "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "lang": args.lang,
            "web_mode": args.web_mode,
            "seed": args.seed,
            "base_url": args.base_url,
            "model": model_id,
            "types": args.types,
            "per_type": args.per_type,
            "num_tasks": len(tasks),
            "repeats": args.repeats,
            "total_runs": len(tasks) * args.repeats,
            "effort": args.effort,
            "typo_effort": args.typo_effort,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
            "longctx_tokens": args.longctx_tokens,
            "hw": {
                "os": f"{platform.system()} {platform.release()}",
                "python": platform.python_version(),
                "gpu": args.hw_gpu,
                "vram": args.hw_vram,
                "engine": args.hw_engine,
                "quant": args.hw_quant,
                "kv": args.hw_kv,
                "ctx": args.hw_ctx,
                "spec": args.hw_spec,
            },
        },
        "scoring": scoring,
        "results": results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"bench_{safe_model}_{args.tier}_{args.lang}_s{args.seed}_{stamp}.json"
    md_path = RESULTS_DIR / f"lcz_report_{safe_model}_{args.tier}_{args.lang}_s{args.seed}_{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_lcz_markdown(report), encoding="utf-8")
    print(f"Saved JSON report : {json_path}")
    print(f"Saved lcz.me MD   : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
