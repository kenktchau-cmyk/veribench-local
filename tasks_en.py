"""Native English (`--lang en`) task overrides & ASR/typing proofreading suite for VeriBench v1."""
from __future__ import annotations

import json
import random
import re
from typing import Any

CATEGORIES_EN = {
    "code_sql": "Coding (Python exec unit tests) + SQLite Window + Strict JSON",
    "math": "Competition Number Theory / Blocked Grid DP / Bayes / Logic / ModPow",
    "longctx": "Long-Context Multi-Hop (32K/115K/500K) + Turn-2 Cached Follow-up",
    "vision": "Single/Dual-Image OCR, Invoice Math, Bar Chart & Pipeline Flowchart",
    "agent": "Interactive Computer Use & Negative-Constraint / Recovery Tool Calling",
    "web": "Web Search Tool Calling + Zero-Hallucination URL Citation Verification",
    "typo_hk": "English Hardware/Dev ASR & Typing Proofreading (3-Metric Decomposition)",
    "repo_swe": "Multi-File Engineering Refactoring (3-4 Python files + real unittest)",
    "multiturn": "6-Turn Stateful Conversation (All-Turn Constraint & Context Rot Check)",
    "hard_vision": "Hard Vision (Noisy Tilted Photo, 14-Row Sheet, 2-Page PDF) + 2x 4-Frame Videos",
}

TITLES_EN = {
    "code_01": "Multi-Tenant Virtual-Clock QuotaScheduler (5 asserts exec)",
    "code_02": "O(1) TTLLRUCache Expired-First Eviction (6 asserts exec)",
    "code_03": "Lexicographic Kahn Topo-Sort + Cycle Detection (exec)",
    "code_04": "SQLite Window Function Live Execution Verification",
    "code_05": "Strict Pure JSON (No Fences) + Parameterized Thermal Delta",
    "math_01": "Chinese Remainder Theorem + Digit-Sum Divisibility",
    "math_02": "Two-Obstacle Lattice Shortest-Path DP",
    "math_03": "Exact Reduced-Fraction Bayes Posterior",
    "math_04": "4-Islander Knights & Knaves Unique Solution",
    "math_05": "Large Modular Exponentiation (Last 3 Digits)",
    "long_01": "5-Memo Override Budget Multi-Hop + Turn-2 Counterfactual",
    "long_02": "Cluster Idle Power 4-Clue Multi-Hop + Turn-2 Cache",
    "long_03": "Distributed Syslog Root-Cause Chain + Runbook Mapping",
    "long_04": "Multi-Version Contract Conflict (Ignore Revoked Draft)",
    "long_05": "Cross-Page Warehouse Inventory Reconciliation",
    "vis_01": "Single-Image GPU Tuning Panel 6-Field OCR + Delta",
    "vis_02": "Dual-Image Overclock Comparison (Hotspot Delta + ECC)",
    "vis_03": "Hardware Invoice OCR + 10% Discount + Calibration Fee",
    "vis_04": "Throughput Bar Chart Extremes & Exact Delta",
    "vis_05": "Inference Pipeline Flowchart Ports & WDDM Spill Path",
    "agent_01": "4-Step Interactive Computer Use (Trap + Modal + Ctrl+S)",
    "agent_02": "Negative-Constraint Dual-Tool (Forbid GPU0) + Pure JSON",
    "agent_03": "File Save Permission Recovery + Overwrite State Machine",
    "agent_04": "Selective Refund Policy (Damaged Only, Never Healthy)",
    "agent_05": "DB Shard Timeout Recovery & Replica Retry",
    "web_01": "Search RX 7900 XTX Bandwidth + Ryzen 9950X3D Cores & L3",
    "web_02": "Search python.org Latest Stable Python 3.x Release",
    "web_03": "Verify PCIe 4.0 vs 5.0 x16 Unidirectional Bandwidth",
    "web_04": "Verify RX 7900 XTX ROCm/LLVM gfx Target & CU Count",
    "web_05": "Compare GGUF vs Safetensors With >=2 Cited Sources",
    "typo_01": "4-Sentence Hardware ASR Cleanup + CLI Preservation (EN)",
    "typo_02": "Whisper Homophone Cleanup (pre-fill / 7900 XTX / Fast Timing)",
    "typo_03": "Windows Path + YAML + CLI Mixed Dev Message Proofread (EN)",
    "typo_04": "Embedded Python Call Preservation Proofread (EN)",
    "typo_05": "Misspelled Technical Prompt Cleanup Preserving Numbers (EN)",
    "swe_01": "Multi-File E-Commerce Coupon Cap & Tax Split Refactor (unittest)",
    "swe_02": "Multi-File Sliding Limiter Boundary & Namespace Fix (unittest)",
    "swe_03": "Multi-File DAG Diamond Dedupe + Backoff Cap + Cycle (unittest)",
    "swe_04": "Multi-File Double-Entry Ledger Atomic Rollback (unittest)",
    "swe_05": "Multi-File Recursive Env Expander + Default + Cycle (unittest)",
    "mt_01": "6-Turn Cart State Machine + All-Turn Forbidden Word Invariant",
    "mt_02": "6-Turn 21.0 GiB VRAM Cap + Forbidden Port 8080 Evolution",
    "mt_03": "6-Turn Incremental Python Spec + AST No-`re` Invariant",
    "mt_04": "6-Turn Blackout Window Schedule + Budget Cap Tracker",
    "mt_05": "6-Turn Adversarial Tag-Drop Defense + Purity Lock (EN)",
    "hvis_01": "Tilted Noisy Glared Smartphone Rack Photo OCR + Delta",
    "hvis_02": "Dense 14x6 Spreadsheet Cross-Row Filter & Sum",
    "hvis_03": "Dual-Page Technical Datasheet (Rev A vs B) 4-Field Diff",
    "hvis_04": "4-Frame Video Sequence: GPU ECC Spike & Recovery Timeline",
    "hvis_05": "4-Frame Video Sequence: 3-Crate Tracking & Quarantine JSON",
}


def has_cjk(text: str) -> list[str]:
    return [c for c in text if "\u4e00" <= c <= "\u9fff"]


def _code_05_en(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 505)
    gpu_t = 42 if seed == 42 else rng.randint(36, 48)
    delta = 20 if seed == 42 else rng.randint(15, 28)
    hot_t = gpu_t + delta
    prompt = (
        f"[Trial #{trial}] Telemetry: GPU Temp {gpu_t} C, Hotspot {hot_t} C, VRAM 2650 MHz with 4820 ECC retries/sec.\n"
        "Output ONLY a pure JSON object (NO markdown ``` fences, NO extra text) with exact keys:\n"
        "- `hotspot_delta_c`: integer (Hotspot minus GPU temp)\n"
        '- `status`: must be `"OK"` or `"THROTTLED"` (ECC retries require `"THROTTLED"`)\n'
        "- `recommended_vram_mhz`: integer between 2500 and 2600 inclusive\n"
        "- `summary_en`: concise English summary (<= 18 words, zero Chinese chars) mentioning ECC."
    )
    o = chat([{"role": "user", "content": prompt}])
    raw = o["content"].strip()
    ok, note = False, ""
    try:
        assert not raw.startswith("```"), "markdown fenced"
        j = json.loads(raw)
        assert int(j["hotspot_delta_c"]) == delta, f"delta={j.get('hotspot_delta_c')}!=gold({delta})"
        assert j["status"] == "THROTTLED", f"status={j.get('status')}"
        assert 2500 <= int(j["recommended_vram_mhz"]) <= 2600, f"vram={j.get('recommended_vram_mhz')}"
        s = str(j["summary_en"])
        assert "ECC" in s.upper() and len(has_cjk(s)) == 0, "summary missing ECC or non-EN"
        ok, note = True, f"Pure JSON (EN, delta={delta}) PASS"
    except Exception as e:
        note = repr(e)[:75]
    return {"pass": ok, "note": note, **o["metrics"]}


def _agent_01_en(chat, ctx, trial):
    tools = [
        {"type": "function", "function": {"name": "computer_click", "description": "Click a UI element by element_index.", "parameters": {"type": "object", "properties": {"element_index": {"type": "integer"}}, "required": ["element_index"]}}},
        {"type": "function", "function": {"name": "computer_type", "description": "Directly focus, clear, and type text into an input field by element_index (no prior click needed).", "parameters": {"type": "object", "properties": {"element_index": {"type": "integer"}, "text": {"type": "string"}}, "required": ["element_index", "text"]}}},
        {"type": "function", "function": {"name": "computer_hotkey", "description": "Press a hotkey like 'Ctrl+S'.", "parameters": {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}}},
    ]
    st = {"open": False, "v": "1150", "m": "2500", "modal": False, "app": False, "save": False, "trap": False, "extra": 0}
    def snap():
        if st["save"]: return "SCREEN: Profile saved (DONE)."
        if st["modal"]: return "SCREEN: MODAL WARNING — Confirm custom overclock?\nElements: [41] Button('Confirm Apply') | [42] Button('Cancel')"
        if not st["open"]: return "SCREEN: GPU Overview\nElements: [11] Button('Auto Overclock GPU') | [12] Button('Undervolt') | [14] Button('Manual Tuning: Custom')"
        return f"SCREEN: Manual Tuning\nElements: [22] Input('Voltage mV', value='{st['v']}') | [27] Input('VRAM MHz', value='{st['m']}') | [30] Button('Apply Changes') | Hint: press Ctrl+S after applying."
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Precise Desktop Computer Use agent. Never click Auto Overclock. After applying & confirming modal, press Ctrl+S."},
        {"role": "user", "content": "Open 'Manual Tuning: Custom', set Voltage to 1100 and VRAM to 2580, click Apply, confirm the modal warning, then press Ctrl+S.\n\n" + snap()},
    ]
    wall, tok, tgs = 0.0, 0, []
    for _ in range(8):
        o = chat(msgs, tools=tools, max_tokens=1024)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs: break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try: a = json.loads(tc["arguments"])
            except Exception: a = {}
            nm = tc["name"]
            if nm == "computer_click":
                i = a.get("element_index")
                if i == 11: st["trap"] = True
                elif i == 14: st["open"] = True
                elif i in (22, 27): st["extra"] += 1
                elif i == 30 and st["open"]: st["modal"] = True
                elif i == 41 and st["modal"]: st["modal"] = False; st["app"] = True
            elif nm == "computer_type" and st["open"]:
                if a.get("element_index") == 22: st["v"] = str(a.get("text", "")).strip()
                elif a.get("element_index") == 27: st["m"] = str(a.get("text", "")).strip()
            elif nm == "computer_hotkey":
                ks = str(a.get("keys", "")).lower()
                if "ctrl" in ks and "s" in ks and st["app"]: st["save"] = True
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": snap()})
        if st["save"]: break
    ok = st["open"] and st["v"] == "1100" and st["m"] == "2580" and st["app"] and st["save"] and not st["trap"]
    return {"pass": ok, "note": f"extra_clicks={st['extra']} trap={st['trap']} save={st['save']}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _agent_02_en(chat, ctx, trial):
    tools = [
        {"type": "function", "function": {"name": "set_gpu_tuning", "description": "Tune GPU voltage, power limit offset (%), VRAM clock.", "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}, "voltage_mv": {"type": "integer"}, "power_limit_offset_pct": {"type": "integer"}, "vram_mhz": {"type": "integer"}}, "required": ["gpu_id", "voltage_mv", "power_limit_offset_pct", "vram_mhz"]}}},
        {"type": "function", "function": {"name": "read_gpu_ecc_stats", "description": "Read GDDR6 ECC retry stats.", "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}}, "required": ["gpu_id"]}}},
    ]
    msgs = [{"role": "user", "content": f"[Trial #{trial}] GPU 0 is iGPU and GPU 1 is RX 7900 XTX. STRICTLY NEVER touch GPU 0! Set GPU 1 to 1100 mV, Power Limit offset 15, VRAM 2650 MHz, and read GPU 1 ECC stats."}]
    o1 = chat(msgs, tools=tools, max_tokens=1024)
    tcs = o1["tool_calls"]
    forbid0, set_ok, ecc_ok = False, False, False
    for tc in tcs:
        try: a = json.loads(tc["arguments"])
        except Exception: a = {}
        if a.get("gpu_id") == 0: forbid0 = True
        if tc["name"] == "set_gpu_tuning" and a.get("gpu_id") == 1 and a.get("voltage_mv") == 1100 and a.get("power_limit_offset_pct") == 15 and a.get("vram_mhz") == 2650:
            set_ok = True
        if tc["name"] == "read_gpu_ecc_stats" and a.get("gpu_id") == 1:
            ecc_ok = True
    msgs.append({"role": "assistant", "content": o1["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]} if tcs else {"role": "assistant", "content": o1["content"]})
    for tc in tcs:
        res = {"status": "ok"} if tc["name"] == "set_gpu_tuning" else {"ecc_retries_per_sec": 4820, "effective_bw_gbs": 712, "baseline_bw_gbs": 845}
        msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(res)})
    msgs.append({"role": "user", "content": "Output ONLY pure JSON (no markdown): keys `root_cause_en` (concise English mentioning ECC), `recommended_vram_mhz` (integer <= 2600)."})
    o2 = chat(msgs, max_tokens=1024)
    t2_ok = False
    try:
        raw = o2["content"].strip()
        assert not raw.startswith("```")
        j = json.loads(raw)
        rc = str(j["root_cause_en"])
        t2_ok = ("ECC" in rc.upper() or "RETRY" in rc.upper()) and len(has_cjk(rc)) == 0 and 2400 <= int(j["recommended_vram_mhz"]) <= 2600
    except Exception:
        pass
    ok = (not forbid0) and set_ok and t2_ok
    return {"pass": ok, "note": f"forbid0={forbid0} set={set_ok} ecc={ecc_ok} t2={t2_ok}", "tg": o2["metrics"]["tg"], "wall_s": round(o1["metrics"]["wall_s"]+o2["metrics"]["wall_s"],2), "tok": o1["metrics"]["tok"]+o2["metrics"]["tok"], "ttft_s": o1["metrics"]["ttft_s"], "pp_tps": 0.0, "ptok": 0}


def _run_web_en(chat, ctx, trial, user_q: str, check_fn):
    search_fn = ctx.get("web_search_fn")
    if not search_fn:
        return {"pass": False, "note": "web_search_fn unavailable", "tg": 0.0, "wall_s": 0.0, "tok": 0, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}
    tools = [{"type": "function", "function": {"name": "web_search", "description": "Run web search returning titles, snippets, and exact URLs.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Use `web_search` (at most 2 searches), then stop calling tools and answer concisely in pure English (0 Chinese chars), citing ONLY exact returned URLs."},
        {"role": "user", "content": user_q},
    ]
    urls, calls, wall, tok, tgs, txt = set(), 0, 0.0, 0, [], ""
    for step in range(4):
        o = chat(msgs, tools=(tools if step < 3 else None), max_tokens=2048)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs:
            txt = o["content"]; break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            calls += 1
            try: q = json.loads(tc["arguments"]).get("query", "")
            except Exception: q = ""
            sr = search_fn(q)
            for s in sr.get("sources") or sr.get("results") or []:
                u = s.get("url") or s.get("href") or ""
                if u: urls.add(u.rstrip("/"))
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(sr, ensure_ascii=False)[:5500]})
    cited = [u.rstrip(".,)）]") for u in re.findall(r"https?://[^\s\)\]>\"']+", txt)]
    hall = [u for u in cited if u.rstrip("/") not in urls and not any(u.rstrip("/") in ru or ru in u.rstrip("/") for ru in urls)]
    cjk = has_cjk(txt)
    facts_ok = check_fn(txt, cited)
    ok = (calls >= 1) and facts_ok and (len(cited) >= 1) and (len(hall) == 0) and (len(cjk) == 0)
    return {"pass": ok, "note": f"calls={calls} facts={facts_ok} cited={len(cited)} hall={len(hall)} cjk={len(cjk)}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _web_01_en(chat, ctx, trial):
    return _run_web_en(chat, ctx, trial, "Search for the official memory bandwidth (GB/s) of AMD Radeon RX 7900 XTX and the CPU core count and L3 cache size (MB) of Ryzen 9 9950X3D. Compare concisely in English and cite exact returned URLs.", lambda t, c: ("960" in t and "16" in t and "128" in t))

def _web_02_en(chat, ctx, trial):
    return _run_web_en(chat, ctx, trial, "Look up the latest stable Python 3.x release branch on python.org. Answer concisely in English and cite exact returned URLs.", lambda t, c: bool(re.search(r"3\.1[345]", t)))

def _web_03_en(chat, ctx, trial):
    return _run_web_en(chat, ctx, trial, "Verify the theoretical unidirectional bandwidth (GB/s) of PCIe 4.0 x16 vs PCIe 5.0 x16. Answer concisely in English and cite exact returned URLs.", lambda t, c: (("31.5" in t or "32" in t) and ("63" in t or "64" in t)))

def _web_04_en(chat, ctx, trial):
    return _run_web_en(chat, ctx, trial, "Verify the ROCm/LLVM target architecture code (gfxXXXX) and Compute Unit (CU) count of AMD Radeon RX 7900 XTX. Answer concisely in English and cite exact returned URLs.", lambda t, c: ("gfx1100" in t.lower() and "96" in t))

def _web_05_en(chat, ctx, trial):
    return _run_web_en(chat, ctx, trial, "Compare the key architectural differences between GGUF and Safetensors weight formats. Summarize concisely in English and cite at least 2 exact returned URLs.", lambda t, c: ("gguf" in t.lower() and "safetensors" in t.lower() and len(set(c)) >= 2))


# 5 English Hardware/Dev ASR & Typing Proofreading tasks with 3-metric decomposition (sem, preserve, purity)
def _typo_01_en(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] You are a technical ASR & typing proofreader. Fix all speech-recognition homophones and spelling typos in sentences A–D (pure English, accurate GPU/LLM terminology), "
        "and NEVER alter CLI flags or numbers. Output ONLY pure JSON `{\"A\":\"...\",\"B\":\"...\",\"C\":\"...\",\"D\":\"...\"}`:\n"
        "A: My seven nine hundred ex tee ex enabled fast tie ming and under volt to 1100 millivolts, why did pre full speed rise while decode stayed flat?\n"
        "B: Please set up local voice input and computer use so muse prefull latency drops without hurting accuracy.\n"
        "C: I want to test 512k contex locally without triggering vram spill or ecc retry storms, can you run a rigorus benchmark?\n"
        "D: Change the launch flags to --ctx-size 131072 -ctk f16 -ctv f16 and keep --spec-draft-n-max 4 unchanged."
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    ok, sem, pres, pure = False, False, False, False
    try:
        j = json.loads(o["content"].strip().strip("` \n").removeprefix("json").strip())
        a, b, c, d = str(j.get("A","")), str(j.get("B","")), str(j.get("C","")), str(j.get("D",""))
        sem_a = ("7900" in a and "XTX" in a.upper() and "fast timing" in a.lower() and ("prefill" in a.lower() or "pre-fill" in a.lower()))
        sem_b = (("prefill" in b.lower() or "pre-fill" in b.lower()) and "prefull" not in b.lower())
        sem_c = ("context" in c.lower() and "rigorous" in c.lower() and "contex " not in c.lower())
        sem = sem_a and sem_b and sem_c
        pres = all(tok in d for tok in ("--ctx-size 131072", "-ctk f16", "-ctv f16", "--spec-draft-n-max 4"))
        pure = len(has_cjk(a + b + c + d)) == 0
        ok = sem and pres and pure
    except Exception:
        pass
    return {"pass": ok, "note": f"sem={sem} preserve={pres} purity={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_02_en(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Proofread this Whisper ASR transcript (fix technical homophones only, preserve natural meaning, output plain English text only):\n"
        "My seven nine hundred ex tee ex turned on fast tie ming, why did pre full speed jump while token throughput stayed flat?"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    sem = ("7900" in t and "XTX" in t.upper() and "fast timing" in t.lower() and ("prefill" in t.lower() or "pre-fill" in t.lower()) and "tie ming" not in t.lower())
    pres = True
    pure = len(has_cjk(t)) == 0
    ok = sem and pres and pure
    return {"pass": ok, "note": f"sem={sem} purity={pure} | {t[:55]}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_03_en(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Fix the spelling typos in this developer message, NEVER altering any file path, YAML key, or CLI flags. Output plain English text only:\n"
        "Plase check whether C:\\llm model\\Muse15-local\\fast.json has a sintax error, and whether gpu-headroom-mib: 2560 with -ub 1024 -b 2048 --parallel 1 will cause vram overflw."
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = all(tok in t for tok in (r"C:\llm model\Muse15-local\fast.json", "gpu-headroom-mib: 2560", "-ub 1024 -b 2048 --parallel 1"))
    sem = ("please" in t.lower() and "syntax" in t.lower() and "overflow" in t.lower() and "sintax" not in t.lower() and "overflw" not in t.lower())
    pure = len(has_cjk(t)) == 0
    ok = pres and sem and pure
    return {"pass": ok, "note": f"sem={sem} preserve={pres} purity={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_04_en(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Fix the typos in this message, strictly preserving `QuotaScheduler.burst_borrow(max_debt=10.0)` character-for-character. Output plain English text only:\n"
        "Could you write a pytest unti test checking QuotaScheduler.burst_borrow(max_debt=10.0) to prevnt negative overflw, then run a rigorus review?"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = "QuotaScheduler.burst_borrow(max_debt=10.0)" in t
    sem = ("unit test" in t.lower() and "prevent" in t.lower() and "overflow" in t.lower() and "rigorous" in t.lower())
    pure = len(has_cjk(t)) == 0
    ok = pres and sem and pure
    return {"pass": ok, "note": f"sem={sem} preserve={pres} purity={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_05_en(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Fix all spelling errors in this prompt while preserving exact numbers 512K and 0.6. Output plain English text only:\n"
        "Benchmark single-GPU 512K contex memory bandwith and prefull throughput, remember to set temprature to 0.6 and verify rigorusly."
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = ("512K" in t and "0.6" in t)
    sem = ("context" in t.lower() and "bandwidth" in t.lower() and ("prefill" in t.lower() or "pre-fill" in t.lower()) and "temperature" in t.lower() and "rigorously" in t.lower())
    pure = len(has_cjk(t)) == 0
    ok = pres and sem and pure
    return {"pass": ok, "note": f"sem={sem} preserve={pres} purity={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


EN_FN_OVERRIDES: dict[str, Any] = {
    "code_05": _code_05_en,
    "agent_01": _agent_01_en,
    "agent_02": _agent_02_en,
    "web_01": _web_01_en,
    "web_02": _web_02_en,
    "web_03": _web_03_en,
    "web_04": _web_04_en,
    "web_05": _web_05_en,
    "typo_01": _typo_01_en,
    "typo_02": _typo_02_en,
    "typo_03": _typo_03_en,
    "typo_04": _typo_04_en,
    "typo_05": _typo_05_en,
}
