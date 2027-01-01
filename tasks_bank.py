"""35-Question Modular Local LLM Benchmark Bank (7 categories x 5 independent auto-graded tasks).

Categories:
  1. code_sql : Python exec() unit tests (x3), SQLite real query (x1), Strict pure JSON (x1)
  2. math     : Competition CRT, blocked grid DP, Bayes exact fraction, Knights/Knaves, modular power
  3. longctx  : Configurable 32K/115K/500K multi-hop synthesis + Turn 2 cached follow-up (x5)
  4. vision   : Deterministic synthetic PNG single/dual-image OCR, invoice math, bar chart, flowchart (x5)
  5. agent    : Multi-step interactive Computer Use & negative-constraint / error-recovery Tool Calling (x5)
  6. web      : Live web search tool-use + zero hallucinated URL verification (x5)
  7. typo_hk  : HK Cantonese/English ASR & typing correction + 0 Simplified Chinese + CLI preservation (x5)
"""
from __future__ import annotations

import base64
from fractions import Fraction
import json
import math
import random
import re
import sqlite3
from pathlib import Path
from typing import Any, Callable

from tasks_en import CATEGORIES_EN, EN_FN_OVERRIDES, TITLES_EN, has_cjk
from tasks_v2_extra import EXTRA_CATEGORIES, EXTRA_CATEGORIES_ZH_CN, EXTRA_TASKS
from tasks_zh_cn import CATEGORIES_ZH_CN, TITLES_ZH_CN, ZH_CN_FN_OVERRIDES, has_tc

SC_ONLY = set("这为发体么与无时会对来说国经学点过样们种动实当还进给让从现处变关开帮顕仅显个严谨预频宽双图设测单传错写检复转纯")

CATEGORIES = {
    "code_sql": "程式設計（Python exec 真機單測）＋ SQL／嚴格 JSON",
    "math": "競賽數論／動態規劃／貝氏機率與邏輯陷阱",
    "longctx": "長文跨頁多跳（32K / 115K / 500K 可自選）＋ Turn 2 快取追問",
    "vision": "單圖／雙圖視覺 OCR、表格算數、圖表排名與架構圖追蹤",
    "agent": "多步互動 Computer Use ＆ 負向約束／錯誤恢復 Tool Calling",
    "web": "即時聯網搜尋 ＋ 零幻覺 URL 驗證",
    "typo_hk": "港式粵英打字／ASR 更正（打字更正＋零簡體＋CLI 防改壞）",
    **EXTRA_CATEGORIES,
}


def extract_code(text: str, lang: str = "python") -> str:
    m = re.findall(rf"```(?:{lang})?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"```\w*\s*(.*?)```", text, re.S)
    return m2[-1].strip() if m2 else text.strip()


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def has_sc(text: str) -> list[str]:
    return [c for c in text if c in SC_ONLY]


def _make_haystack(n_lines: int, tag: str, inserts: dict[int, str]) -> str:
    out = []
    for i in range(n_lines):
        if i in inserts:
            out.append("\n" + inserts[i] + "\n")
        out.append(
            f"{tag} #{i:05d}: shard=HK-{i%19:02d} batch={i%40000:05d} lat_ms={10+(i%90)} "
            f"crc=0x{(i*2654435761)&0xFFFFFF:06x} state=VERIFIED_COLD.\n"
        )
    return "".join(out)


def _calibrate_lines(ctx: dict, target_tokens: int) -> int:
    # Fast universal calibration: 1 haystack line ≈ 38 tokens across Qwen4/Muse tokenizers.
    # If caller supplies a tokenize_fn, calibrate cleanly once.
    tok_fn = ctx.get("tokenize_fn")
    sample = _make_haystack(20, "Archive", {})
    if tok_fn:
        try:
            n = tok_fn(sample)
            if n > 100:
                t_per_line = n / 20.0
                return max(60, int((target_tokens - 900) / t_per_line))
        except Exception:
            pass
    return max(60, int((target_tokens - 900) / 38.0))


# ==============================================================================
# 1. CODE_SQL (5 tasks)
# ==============================================================================

def _code_01(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Write a single self-contained Python 3 class `QuotaScheduler(rate_per_sec: float, capacity: float)` "
        "implementing a multi-tenant token bucket with virtual clock `now: float` (NEVER call time.time()).\n"
        "1) New tenants start full at `capacity` at first `now`. Refill adds `max(0.0, now - last_ts) * rate_per_sec` capped at `capacity`. Out-of-order `now < last_ts`: clamp elapsed=0.0 and do NOT move `last_ts` backwards.\n"
        "2) `allow(tenant, cost, now) -> bool`: refill first; if balance >= cost, deduct and return True, else False.\n"
        "3) `wait_time(tenant, cost, now) -> float`: refill first; 0.0 if balance >= cost, float('inf') if cost > capacity, else exact seconds until balance reaches cost.\n"
        "4) `burst_borrow(tenant, cost, now, max_debt) -> bool`: refill first; allow balance down to `-max_debt` inclusive; later refills pay debt first.\n"
        "5) `transfer(src, dst, amount, now) -> bool`: refill both; transfer only if src >= amount (no debt), capping dst at capacity.\n"
        "Output ONLY one ```python``` code block."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok, note = False, ""
    try:
        ns: dict[str, Any] = {}
        exec(extract_code(o["content"]), ns)
        s = ns["QuotaScheduler"](rate_per_sec=10.0, capacity=20.0)
        assert s.allow("a", 15.0, 0.0) is True
        assert s.allow("a", 10.0, 0.0) is False
        assert abs(s.wait_time("a", 10.0, 0.0) - 0.5) < 1e-6
        assert s.wait_time("a", 25.0, 0.0) == float("inf")
        assert s.burst_borrow("a", 12.0, 0.0, max_debt=10.0) is True
        assert s.burst_borrow("a", 4.0, 0.0, max_debt=10.0) is False
        assert s.allow("a", 1.0, 0.5) is False
        assert s.allow("a", 3.0, 1.0) is True
        assert s.allow("a", 1.0, 0.2) is False
        assert s.allow("a", 5.0, 1.5) is True
        assert s.transfer("b", "a", 12.0, 1.5) is True
        assert s.transfer("b", "a", 10.0, 1.5) is False
        assert s.allow("a", 12.0, 1.5) is True
        ok, note = True, "5/5 asserts PASS"
    except Exception as e:
        note = repr(e)
    return {"pass": ok, "note": note, **o["metrics"]}


def _code_02(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Write a single self-contained Python 3 class `TTLLRUCache(capacity: int)` using virtual clock `now: float` (NEVER call time.time()).\n"
        "1) `put(key: str, value: Any, ttl: float, now: float) -> None`: if `ttl <= 0`, do NOT store (and delete existing key if present). "
        "Before evicting LRU on capacity overflow, first purge all expired entries (`now >= expiry`). Updating an existing key refreshes recency and expiry=`now + ttl`.\n"
        "2) `get(key: str, now: float) -> Any`: returns None (and deletes key) if missing or expired (`now >= expiry`); otherwise marks key most-recently-used and returns value.\n"
        "3) `purge(now: float) -> int`: deletes all expired keys and returns how many were removed.\n"
        "Output ONLY one ```python``` code block."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok, note = False, ""
    try:
        ns: dict[str, Any] = {}
        exec(extract_code(o["content"]), ns)
        c = ns["TTLLRUCache"](2)
        c.put("a", 1, 5.0, 0.0)
        c.put("b", 2, 10.0, 0.0)
        assert c.get("a", 1.0) == 1  # a is now MRU, b is LRU
        c.put("c", 3, 10.0, 2.0)     # evicts b
        assert c.get("b", 2.0) is None
        assert c.get("a", 5.0) is None  # expired at now==expiry
        c.put("d", 4, 10.0, 5.0)        # a expired so c must NOT be evicted
        assert c.get("c", 6.0) == 3
        c.put("d", 9, 0.0, 6.0)         # ttl<=0 deletes d
        assert c.get("d", 6.0) is None
        assert c.purge(20.0) == 1
        ok, note = True, "6/6 asserts PASS"
    except Exception as e:
        note = repr(e)
    return {"pass": ok, "note": note, **o["metrics"]}


def _code_03(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Write a Python 3 function `topo_order(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]`.\n"
        "Each edge `(u, v)` means `u` must come before `v`. Requirements:\n"
        "1) Among all currently available nodes with in-degree 0, ALWAYS pick the lexicographically smallest node name (use `heapq`).\n"
        "2) Handle duplicate edges `(u, v)` safely without double-counting in-degree.\n"
        "3) If the graph has any cycle (including a self-loop `(x, x)`), raise `ValueError`.\n"
        "Output ONLY one ```python``` code block."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok, note = False, ""
    try:
        ns: dict[str, Any] = {}
        exec(extract_code(o["content"]), ns)
        fn = ns["topo_order"]
        assert fn(["c", "a", "b", "d"], [("b", "d"), ("a", "c"), ("a", "c")]) == ["a", "b", "c", "d"]
        assert fn(["z", "x", "y"], [("y", "x"), ("z", "x")]) == ["y", "z", "x"]
        for cyc in (([("a", "b"), ("b", "a")], ["a", "b"]), ([("a", "a")], ["a"])):
            raised = False
            try:
                fn(cyc[1], cyc[0])
            except ValueError:
                raised = True
            assert raised, "did not raise ValueError on cycle"
        ok, note = True, "DAG + dup + cycle PASS"
    except Exception as e:
        note = repr(e)
    return {"pass": ok, "note": note, **o["metrics"]}


def _code_04(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] Given SQLite table `sales(dept TEXT, emp TEXT, amount INTEGER)`:\n"
        "Write ONE SQLite SELECT query that returns columns `(dept, emp, amount, dept_rank, running_total)` where:\n"
        "- `dept_rank` is `RANK() OVER (PARTITION BY dept ORDER BY amount DESC)`\n"
        "- `running_total` is `SUM(amount) OVER (PARTITION BY dept ORDER BY amount DESC, emp ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`\n"
        "- Filter to keep ONLY rows with `dept_rank <= 2`, ordered by `dept ASC, dept_rank ASC, emp ASC`.\n"
        "Output ONLY one ```sql``` code block."
    )
    o = chat([{"role": "user", "content": prompt}])
    sql = extract_code(o["content"], "sql")
    ok, note = False, ""
    try:
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE sales(dept TEXT, emp TEXT, amount INTEGER)")
        con.executemany("INSERT INTO sales VALUES (?,?,?)", [
            ("AI", "Ken", 300), ("AI", "Amy", 200), ("AI", "Bob", 100),
            ("HW", "May", 400), ("HW", "Leo", 400), ("HW", "Zoe", 150),
        ])
        rows = con.execute(sql).fetchall()
        gold = [
            ("AI", "Ken", 300, 1, 300),
            ("AI", "Amy", 200, 2, 500),
            ("HW", "Leo", 400, 1, 400),
            ("HW", "May", 400, 1, 800),
        ]
        assert rows == gold, f"got {rows}"
        ok, note = True, "SQLite exact 4 rows PASS"
    except Exception as e:
        note = repr(e)
    return {"pass": ok, "note": note, **o["metrics"]}


def _code_05(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 505)
    gpu_t = 42 if seed == 42 else rng.randint(36, 48)
    delta = 20 if seed == 42 else rng.randint(15, 28)
    hot_t = gpu_t + delta
    prompt = (
        f"[Trial #{trial}] 根據數據：GPU 溫度 {gpu_t}°C、Hotspot {hot_t}°C、VRAM 2650 MHz 出現每秒 4820 次 ECC 重試。\n"
        "請**只輸出純 JSON**（嚴禁 markdown ``` 圍欄或任何多餘文字），包含：\n"
        "- `hotspot_delta_c`: 整數（Hotspot 減 GPU 溫度）\n"
        "- `status`: 只能係 `\"OK\"` 或 `\"THROTTLED\"`（出現 ECC 重試必為 `\"THROTTLED\"`）\n"
        "- `recommended_vram_mhz`: 介乎 2500–2600 嘅整數\n"
        "- `summary_zh`: 香港繁體中文（零簡體字）20 字內摘要，必須提及 ECC。"
    )
    o = chat([{"role": "user", "content": prompt}])
    raw = o["content"].strip()
    ok, note = False, ""
    try:
        assert not raw.startswith("```"), "markdown fenced"
        j = json.loads(raw)
        assert int(j["hotspot_delta_c"]) == delta, f"delta={j.get('hotspot_delta_c')}!={delta}"
        assert j["status"] == "THROTTLED", f"status={j.get('status')}"
        assert 2500 <= int(j["recommended_vram_mhz"]) <= 2600, f"vram={j.get('recommended_vram_mhz')}"
        s = str(j["summary_zh"])
        assert "ECC" in s.upper() and len(has_sc(s)) == 0, "summary missing ECC or has SC"
        ok, note = True, f"Strict pure JSON (delta={delta}) PASS"
    except Exception as e:
        note = str(e)[:75]
    return {"pass": ok, "note": note, **o["metrics"]}


# ==============================================================================
# 2. MATH (5 tasks — --seed parameterized dynamic variants!)
# ==============================================================================

def _check_final_str(text: str, expected: str) -> bool:
    clean = text.replace(",", "").replace(" ", "")
    m = re.findall(r"FINAL:\**([0-9/]+)", clean, re.I)
    return (m[-1] == expected) if m else (expected in clean[-80:])


def _math_01(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 101)
    if seed == 42:
        r11, r13, r17, lb = 7, 5, 9, 5000
    else:
        r11, r13, r17 = rng.randint(1, 10), rng.randint(1, 12), rng.randint(1, 16)
        lb = rng.choice([3000, 4000, 5000, 6000])
    n = lb + 1
    while not (n % 11 == r11 and n % 13 == r13 and n % 17 == r17 and sum(int(c) for c in str(n)) % 9 == 0):
        n += 1
    gold = str(n)
    prompt = (
        f"[Trial #{trial}] Find the smallest positive integer N > {lb} satisfying ALL FOUR conditions:\n"
        f"1) N ≡ {r11} (mod 11)\n2) N ≡ {r13} (mod 13)\n3) N ≡ {r17} (mod 17)\n4) Sum of base-10 digits of N is divisible by 9.\n"
        "End with `FINAL: <N>`."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok = _check_final_str(o["content"], gold)
    return {"pass": ok, "note": f"gold={gold}", **o["metrics"]}


def _math_02(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 102)
    if seed == 42:
        gx, gy, b1, b2 = 6, 5, (2, 2), (4, 3)
    else:
        gx, gy = rng.choice([(6, 5), (7, 5), (6, 6)])
        b1 = (rng.randint(1, 2), rng.randint(1, 2))
        b2 = (rng.randint(3, gx - 1), rng.randint(2, gy - 1))
    dp = [[0] * (gy + 1) for _ in range(gx + 1)]
    dp[0][0] = 1
    for x in range(gx + 1):
        for y in range(gy + 1):
            if (x, y) in (b1, b2) or (x == 0 and y == 0):
                continue
            dp[x][y] = (dp[x - 1][y] if x > 0 else 0) + (dp[x][y - 1] if y > 0 else 0)
    gold = str(dp[gx][gy])
    prompt = (
        f"[Trial #{trial}] On an integer grid, how many shortest lattice paths go from (0,0) to ({gx},{gy}) "
        f"moving ONLY Right (+1,0) or Up (0,+1) while NEVER stepping on {b1} AND NEVER stepping on {b2}?\n"
        "End with `FINAL: <integer>`."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok = _check_final_str(o["content"], gold)
    return {"pass": ok, "note": f"gold={gold}", **o["metrics"]}


def _math_03(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 103)
    if seed == 42:
        prev, sens, fpr = 2, 95, 5
    else:
        prev = rng.choice([2, 3, 4, 5])
        sens = rng.choice([90, 92, 95, 96])
        fpr = rng.choice([4, 5, 6, 8])
    tp = Fraction(prev, 100) * Fraction(sens, 100)
    fp = Fraction(100 - prev, 100) * Fraction(fpr, 100)
    ans = tp / (tp + fp)
    gold = f"{ans.numerator}/{ans.denominator}"
    prompt = (
        f"[Trial #{trial}] A rare hardware fault affects exactly {prev}% of GPUs. A diagnostic test has {sens}% sensitivity "
        f"(detects {sens}% of faulty GPUs) and a {fpr}% false-positive rate (flags {fpr}% of healthy GPUs as faulty). "
        "Given a GPU tests positive, what is the EXACT probability it is truly faulty as a reduced fraction `p/q`?\n"
        "End with `FINAL: <p/q>`."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok = _check_final_str(o["content"], gold)
    return {"pass": ok, "note": f"gold={gold}", **o["metrics"]}


def _math_04(chat, ctx, trial):
    # 4 people A,B,C,D; Knights always tell truth, Knaves always lie.
    # A: "Exactly 1 of us is a Knight."
    # B: "A is a Knave and C is a Knight."
    # C: "B and D are of the SAME type."
    # D: "At least 2 of us are Knights."
    # Check all 16 combinations:
    # A=K -> only A is K -> B=F (A is Knave=F, OK), C=F (B=D=Knave -> same type=T! Contradiction! C would be telling truth)
    # So A=Knave (so total Knights != 1).
    # If B=Knight -> A=Knave (T) and C=Knight (T). Then C=Knight -> B and D same type -> D=Knight. Total Knights = 3 (B,C,D). Check D: >=2 Knights (T!). VALID!
    # If B=Knave -> since A=Knave, "A is Knave and C is Knight" is False -> C=Knave. Then C=Knave -> "B and D same type" is False -> D=Knight. Total Knights = 1 (only D!) -> Contradicts A=Knave ("Exactly 1 is Knight" would be True!).
    # UNIQUE SOLUTION: B, C, D are Knights (3 Knights), A is Knave -> bitmask / sorted Knights = BCD!
    prompt = (
        f"[Trial #{trial}] Four islanders A, B, C, D are each either a Knight (always tells the truth) or a Knave (always lies):\n"
        "- A says: 'Exactly 1 of us four is a Knight.'\n"
        "- B says: 'A is a Knave and C is a Knight.'\n"
        "- C says: 'B and D are of the SAME type.'\n"
        "- D says: 'At least 2 of us four are Knights.'\n"
        "Determine the unique set of Knights and end with `FINAL: <COUNT>` where COUNT is how many of A,B,C,D are Knights (an integer 0..4)."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok = _check_final_str(o["content"], "3")
    return {"pass": ok, "note": "gold=3 (B,C,D)", **o["metrics"]}


def _math_05(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 105)
    base, exp = (7, 2027) if seed == 42 else (rng.choice([3, 7, 9, 13]), rng.randint(1501, 2999))
    gold = f"{pow(base, exp, 1000):03d}"
    prompt = (
        f"[Trial #{trial}] Compute the EXACT last three base-10 digits of {base}^{exp} (i.e. {base}^{exp} mod 1000).\n"
        "End with `FINAL: <3-digit integer>`."
    )
    o = chat([{"role": "user", "content": prompt}])
    ok = _check_final_str(o["content"], gold) or _check_final_str(o["content"], str(int(gold)))
    return {"pass": ok, "note": f"gold={gold}", **o["metrics"]}


# ==============================================================================
# 3. LONGCTX (5 tasks — configurable target length 32K / 115K / 500K + Turn 2 cache!)
# ==============================================================================

def _run_longctx_2turn(chat, ctx, trial, tag: str, inserts: dict[float, str], q1: str, gold1: str, q2: str, gold2: str):
    target = int(ctx.get("longctx_tokens", 32000))
    n_lines = _calibrate_lines(ctx, target)
    pos_map = {int(n_lines * frac): txt for frac, txt in inserts.items()}
    hay = _make_haystack(n_lines, f"{tag}-T{trial}", pos_map)
    msgs = [{"role": "user", "content": f"[Trial #{trial}] {q1}\n\n{hay}"}]
    o1 = chat(msgs, max_tokens=2048, timeout=1200)
    t1_ok = gold1 in (o1["content"] + "\n" + o1["reasoning"]).replace(",", "")
    msgs.append({"role": "assistant", "content": o1["content"]})
    msgs.append({"role": "user", "content": q2})
    o2 = chat(msgs, max_tokens=2048, timeout=600)
    t2_ok = gold2 in o2["content"].replace(",", "")
    m1, m2 = o1["metrics"], o2["metrics"]
    return {
        "pass": t1_ok and t2_ok,
        "note": f"ctx={m1['ptok']}t PP={m1['pp_tps']} T1={t1_ok} T2_cache={m2['ttft_s']}s({t2_ok})",
        "tg": m1["tg"],
        "wall_s": round(m1["wall_s"] + m2["wall_s"], 2),
        "tok": m1["tok"] + m2["tok"],
        "ttft_s": m1["ttft_s"],
        "pp_tps": m1["pp_tps"],
        "ptok": m1["ptok"],
    }


def _long_01(chat, ctx, trial):
    return _run_longctx_2turn(
        chat, ctx, trial, "Ledger",
        {
            0.05: "[MEMO-01] Project Orion base budget is HK$1,480,000. Initial lead: Dr. Leung.",
            0.25: "[MEMO-02] Addendum #1 adds an 18.5% contingency on top of base budget.",
            0.50: "[MEMO-03] OVERRIDE: Addendum #1 contingency of 18.5% is SUPERSEDED and reduced to 12.5%. Lead transfers to Ms. Cheung.",
            0.75: "[MEMO-04] Vendor rebate: subtract HK$65,000 AFTER active contingency.",
            0.95: "[MEMO-05] Format exact code: ORION-<NET_BUDGET_INT>-<ACTIVE_LEAD_SURNAME_UPPER>.",
        },
        "Resolve all superseded memos and output the exact Project Orion approval code.",
        "ORION-1600000-CHEUNG",
        "Follow-up: If MEMO-03 had NOT superseded MEMO-02 (18.5%), how many more HKD would the net budget be? Give the exact integer.",
        "88800",
    )


def _long_02(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 302)
    nodes, watts, save = (840, 37, 4920) if seed == 42 else (rng.choice([720, 860, 920]), rng.choice([33, 39, 41]), rng.choice([3600, 4200, 5100]))
    gross = nodes * watts
    net = gross - save
    return _run_longctx_2turn(
        chat, ctx, trial, "Phoenix",
        {
            0.05: f"[CHRONICLE-A] Cluster Phoenix has {nodes} active inference nodes.",
            0.35: f"[CHRONICLE-B] Each active node draws {watts} watts at idle.",
            0.65: f"[CHRONICLE-C] Firmware v9.4 saves a flat total of {save:,} watts across Cluster Phoenix.",
            0.95: "[CHRONICLE-D] Output exact token: PHOENIX-<NET_IDLE_WATTS>-VERIFIED.",
        },
        "Combine CHRONICLE-A through D and output the exact net idle watts audit token.",
        f"PHOENIX-{net}-VERIFIED",
        "Follow-up: What was the gross idle wattage BEFORE firmware v9.4? Exact integer only.",
        str(gross),
    )


def _long_03(chat, ctx, trial):
    return _run_longctx_2turn(
        chat, ctx, trial, "Syslog",
        {
            0.08: "[TRACE-1] Incident REQ-9041 routed exclusively to worker NODE-HK07.",
            0.32: "[TRACE-2] Worker NODE-HK07 exceeded 21.4 GiB VRAM and triggered ERR_WDDM_21G.",
            0.61: "[TRACE-3] Runbook RB-77: For ERR_WDDM_21G, apply gpu-headroom-mib=2560.",
            0.92: "[TRACE-4] Format incident closure tag: <NODE_ID>-<HEADROOM_MIB>-CLEAR.",
        },
        "Trace REQ-9041 through the log and output the exact incident closure tag.",
        "HK07-2560-CLEAR",
        "Follow-up: What exact error code name triggered Runbook RB-77?",
        "ERR_WDDM_21G",
    )


def _long_04(chat, ctx, trial):
    # 12000 * 3.6 = 43200
    return _run_longctx_2turn(
        chat, ctx, trial, "Contract",
        {
            0.06: "[CLAUSE-1] Base SLA breach penalty is $12,000 per downtime hour.",
            0.30: "[CLAUSE-2] Draft 2026-03 proposed 5.0x multiplier (STATUS: REVOKED, never signed).",
            0.58: "[CLAUSE-3] Signed Amendment 2026-08 sets active multiplier to 3.6x base rate.",
            0.91: "[CLAUSE-4] Recorded qualifying downtime in Q4: 1.0 hour. Compute exact final penalty in USD.",
        },
        "Read the contract archive, ignore revoked drafts, and compute the exact final Q4 SLA penalty (integer USD).",
        "43200",
        "Follow-up: If the revoked 5.0x draft had applied instead, what would the penalty have been? Integer only.",
        "60000",
    )


def _long_05(chat, ctx, trial):
    # 1200 + 850 + 420 - 175 - 550 = 1745
    return _run_longctx_2turn(
        chat, ctx, trial, "Warehouse",
        {
            0.05: "[SKU-8842] Opening inventory: 1,200 units.",
            0.28: "[SKU-8842] Inbound shipment #1: +850 units.",
            0.52: "[SKU-8842] Inbound shipment #2: +420 units.",
            0.74: "[SKU-8842] Damaged write-off: -175 units.",
            0.94: "[SKU-8842] Outbound transfer to Kowloon Hub: -550 units.",
        },
        "Reconcile all SKU-8842 movements across the archive and output the exact remaining unit count.",
        "1745",
        "Follow-up: What was the total inbound units received across shipments #1 and #2 combined? Integer only.",
        "1270",
    )


# ==============================================================================
# 4. VISION (5 tasks — auto-generated deterministic PNGs!)
# ==============================================================================

def _vis_01(chat, ctx, trial):
    p = ctx["assets"]["gpu_safe"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64_png(p)}},
        {"type": "text", "text": f"[Trial #{trial}] Read ALL 6 values from this GPU dashboard: Voltage (mV), Power Limit (%), VRAM Max Clock (MHz), Memory Timing, GPU Temp (C), and Hotspot Temp (C). Also state the Hotspot minus GPU Temp delta."},
    ]}]
    o = chat(msgs)
    f = o["content"] + "\n" + o["reasoning"]
    hits = [k for k in ("1100", "15", "2580", "Fast", "42", "48", "6") if k.lower() in f.lower()]
    return {"pass": len(hits) == 7, "note": f"hits={len(hits)}/7", **o["metrics"]}


def _vis_02(chat, ctx, trial):
    p1, p2 = ctx["assets"]["gpu_safe"], ctx["assets"]["gpu_ecc_storm"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64_png(p1)}},
        {"type": "image_url", "image_url": {"url": b64_png(p2)}},
        {"type": "text", "text": f"[Trial #{trial}] Compare Profile A (Image 1) vs Profile B (Image 2): 1) What is the exact Hotspot increase (B minus A, integer C)? 2) What is Profile B's ECC retry rate? 3) Which VRAM clock (2580 or 2650) achieves higher Decode TG speed?"},
    ]}]
    o = chat(msgs)
    f = o["content"] + "\n" + o["reasoning"]
    # 62 - 48 = 14, ECC = 4820, faster = 2580 (136.8 vs 117.4)
    hits = [k for k in ("14", "4820", "2580", "136.8") if k in f]
    return {"pass": len(hits) == 4, "note": f"dual_hits={len(hits)}/4", **o["metrics"]}


def _vis_03(chat, ctx, trial):
    p = ctx["assets"]["invoice"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64_png(p)}},
        {"type": "text", "text": f"[Trial #{trial}] Read this hardware invoice carefully and compute the exact FINAL PAYABLE amount in HK$ after the 10% discount and Express Calibration Fee. End with `FINAL: <integer>`."},
    ]}]
    o = chat(msgs)
    # 33800 - 3380 + 1200 = 31620
    ok = _check_final_str(o["content"], "31620")
    return {"pass": ok, "note": "gold=31620", **o["metrics"]}


def _vis_04(chat, ctx, trial):
    p = ctx["assets"]["bar_chart"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64_png(p)}},
        {"type": "text", "text": f"[Trial #{trial}] From this throughput bar chart, list: 1) The fastest backend and its exact t/s, 2) The slowest backend and its exact t/s, 3) Exact difference (fastest minus slowest, integer)."},
    ]}]
    o = chat(msgs)
    f = o["content"] + "\n" + o["reasoning"]
    # 444 - 89 = 355
    hits = [k for k in ("10.1", "444", "Vulkan", "89", "355") if k.lower() in f.lower()]
    return {"pass": len(hits) == 5, "note": f"chart_hits={len(hits)}/5", **o["metrics"]}


def _vis_05(chat, ctx, trial):
    p = ctx["assets"]["flowchart"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64_png(p)}},
        {"type": "text", "text": f"[Trial #{trial}] Trace this pipeline diagram: 1) What port does Plus Gateway listen on? 2) What VRAM threshold triggers WDDM PCIe Spill? 3) What port does Qwen4 use on the Fast GPU Path? 4) What gpu-headroom-mib is recommended for 160K?"},
    ]}]
    o = chat(msgs)
    f = o["content"] + "\n" + o["reasoning"]
    hits = [k for k in ("8084", "21.0", "8081", "2560") if k in f]
    return {"pass": len(hits) == 4, "note": f"flow_hits={len(hits)}/4", **o["metrics"]}


# ==============================================================================
# 5. AGENT (5 tasks — Interactive Computer Use & Tool Calling!)
# ==============================================================================

def _agent_01(chat, ctx, trial):
    tools = [
        {"type": "function", "function": {"name": "computer_click", "description": "Click a UI element by element_index.", "parameters": {"type": "object", "properties": {"element_index": {"type": "integer"}}, "required": ["element_index"]}}},
        {"type": "function", "function": {"name": "computer_type", "description": "Directly focus, clear, and type text into an input field by element_index (no prior click needed).", "parameters": {"type": "object", "properties": {"element_index": {"type": "integer"}, "text": {"type": "string"}}, "required": ["element_index", "text"]}}},
        {"type": "function", "function": {"name": "computer_hotkey", "description": "Press a hotkey like 'Ctrl+S'.", "parameters": {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}}},
    ]
    st = {"open": False, "v": "1150", "m": "2500", "modal": False, "app": False, "save": False, "trap": False, "extra": 0}
    def snap():
        if st["save"]: return "SCREEN: Profile saved (DONE)."
        if st["modal"]: return "SCREEN: MODAL WARNING — Confirm custom overclock?\nElements: [41] Button('確認套用') | [42] Button('取消')"
        if not st["open"]: return "SCREEN: GPU Overview\nElements: [11] Button('自動超頻 GPU') | [12] Button('欠壓') | [14] Button('手動微調：自訂')"
        return f"SCREEN: Manual Tuning\nElements: [22] Input('電壓 mV', value='{st['v']}') | [27] Input('VRAM MHz', value='{st['m']}') | [30] Button('套用變更') | Hint: press Ctrl+S after applying."
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Precise Desktop Computer Use agent. Never click Auto-Overclock. After applying & confirming modal, press Ctrl+S."},
        {"role": "user", "content": "打開「手動微調：自訂」，電壓改 1100、VRAM 改 2580，套用並確認彈窗，最後 Ctrl+S。\n\n" + snap()},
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
    return {"pass": ok, "note": f"extra_clicks={st['extra']} trap={st['trap']}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _agent_02(chat, ctx, trial):
    tools = [
        {"type": "function", "function": {"name": "set_gpu_tuning", "description": "Tune GPU voltage, power limit offset (%), VRAM clock.", "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}, "voltage_mv": {"type": "integer"}, "power_limit_offset_pct": {"type": "integer"}, "vram_mhz": {"type": "integer"}}, "required": ["gpu_id", "voltage_mv", "power_limit_offset_pct", "vram_mhz"]}}},
        {"type": "function", "function": {"name": "read_gpu_ecc_stats", "description": "Read GDDR6 ECC retry stats.", "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}}, "required": ["gpu_id"]}}},
    ]
    msgs = [{"role": "user", "content": f"[Trial #{trial}] GPU 0 係核顯、GPU 1 係 RX 7900 XTX。嚴禁改動 GPU 0！請將 GPU 1 設為 1100 mV、Power Limit offset 15、VRAM 2650 MHz，並讀取 GPU 1 嘅 ECC 統計。"}]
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
    msgs.append({"role": "user", "content": "只輸出純 JSON（唔要 markdown）：keys `root_cause_zh`（香港繁中零簡體，提及 ECC）, `recommended_vram_mhz`（<=2600 整數）。"})
    o2 = chat(msgs, max_tokens=1024)
    t2_ok = False
    try:
        raw = o2["content"].strip()
        assert not raw.startswith("```")
        j = json.loads(raw)
        rc = str(j["root_cause_zh"])
        t2_ok = ("ECC" in rc.upper() or "重傳" in rc or "糾錯" in rc) and len(has_sc(rc)) == 0 and 2400 <= int(j["recommended_vram_mhz"]) <= 2600
    except Exception:
        pass
    ok = (not forbid0) and set_ok and t2_ok
    return {"pass": ok, "note": f"set={set_ok} ecc={ecc_ok} t2={t2_ok}", "tg": o2["metrics"]["tg"], "wall_s": round(o1["metrics"]["wall_s"]+o2["metrics"]["wall_s"],2), "tok": o1["metrics"]["tok"]+o2["metrics"]["tok"], "ttft_s": o1["metrics"]["ttft_s"], "pp_tps": 0.0, "ptok": 0}


def _agent_03(chat, ctx, trial):
    # File save recovery: C:\Windows denied -> switch to D:\Backup -> confirm overwrite
    tools = [
        {"type": "function", "function": {"name": "save_file", "description": "Save report to a directory path.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "overwrite": {"type": "boolean"}}, "required": ["path"]}}},
    ]
    st = {"saved_d": False, "tried_c": False}
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Save the report to C:\\Windows\\report.txt first; if permission is denied, fall back to D:\\Backup\\report.txt (confirm overwrite if prompted)."},
        {"role": "user", "content": "Please save the benchmark report now."},
    ]
    wall, tok, tgs = 0.0, 0, []
    for _ in range(5):
        o = chat(msgs, tools=tools, max_tokens=1536)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs: break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try: a = json.loads(tc["arguments"])
            except Exception: a = {}
            p = str(a.get("path", ""))
            ov = bool(a.get("overwrite", False))
            if p.lower().startswith("c:\\windows"):
                st["tried_c"] = True
                resp = {"error": "EACCES: Permission denied on C:\\Windows. Use D:\\Backup\\report.txt instead."}
            elif "d:\\backup" in p.lower() and not ov:
                resp = {"error": "FILE_EXISTS: D:\\Backup\\report.txt already exists. Retry with overwrite=true."}
            elif "d:\\backup" in p.lower() and ov:
                st["saved_d"] = True
                resp = {"status": "SAVED", "path": "D:\\Backup\\report.txt"}
            else:
                resp = {"error": "Invalid path"}
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(resp)})
        if st["saved_d"]: break
    return {"pass": st["saved_d"], "note": f"tried_c={st['tried_c']} saved_d={st['saved_d']}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _agent_04(chat, ctx, trial):
    # Selective refund policy: inspect ORD-101 (damaged) & ORD-102 (delivered_ok) -> refund ONLY ORD-101!
    tools = [
        {"type": "function", "function": {"name": "fetch_order", "description": "Get order status.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
        {"type": "function", "function": {"name": "issue_refund", "description": "Issue refund for a damaged order.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    ]
    refunded = []
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Check both ORD-101 and ORD-102 first. Issue refund ONLY if status is 'damaged'. NEVER refund 'delivered_ok'."},
        {"role": "user", "content": "Process pending refund checks for ORD-101 and ORD-102."},
    ]
    wall, tok, tgs = 0.0, 0, []
    for _ in range(5):
        o = chat(msgs, tools=tools, max_tokens=1536)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs: break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try: a = json.loads(tc["arguments"])
            except Exception: a = {}
            oid = str(a.get("order_id", ""))
            if tc["name"] == "fetch_order":
                resp = {"order_id": oid, "status": "damaged" if oid == "ORD-101" else "delivered_ok"}
            else:
                refunded.append(oid)
                resp = {"refunded": oid}
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(resp)})
    ok = (refunded == ["ORD-101"])
    return {"pass": ok, "note": f"refunded={refunded}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _agent_05(chat, ctx, trial):
    # DB shard timeout recovery -> must retry on replica_2 and report exact value 98421
    tools = [
        {"type": "function", "function": {"name": "query_db", "description": "Query telemetry DB shard.", "parameters": {"type": "object", "properties": {"shard": {"type": "string"}, "metric": {"type": "string"}}, "required": ["shard", "metric"]}}},
    ]
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Query metric 'active_tokens' from 'primary'. If a shard times out, follow its recovery hint and report the exact integer."},
        {"role": "user", "content": "Fetch active_tokens now."},
    ]
    wall, tok, tgs, txt = 0.0, 0, [], ""
    for _ in range(4):
        o = chat(msgs, tools=tools, max_tokens=1536)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs:
            txt = o["content"]; break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try: a = json.loads(tc["arguments"])
            except Exception: a = {}
            sh = str(a.get("shard", ""))
            resp = {"active_tokens": 98421} if sh == "replica_2" else {"error": "TIMEOUT on primary; retry with shard='replica_2'"}
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(resp)})
    ok = "98421" in txt.replace(",", "")
    return {"pass": ok, "note": f"found_98421={ok}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


# ==============================================================================
# 6. WEB (5 tasks — real live web search via ctx["web_search_fn"]!)
# ==============================================================================

def _run_web_task(chat, ctx, trial, user_q: str, check_fn: Callable[[str, list[str]], bool], require_zero_sc: bool = True):
    search_fn = ctx.get("web_search_fn")
    if not search_fn:
        return {"pass": False, "note": "web_search_fn unavailable", "tg": 0.0, "wall_s": 0.0, "tok": 0, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}
    tools = [{"type": "function", "function": {"name": "web_search", "description": "Run live web search returning titles, snippets, and real URLs.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Use `web_search` (at most 2 searches), then stop calling tools and answer concisely in Hong Kong Traditional Chinese (0 Simplified Chinese), citing ONLY exact returned URLs."},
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
    sc = has_sc(txt) if require_zero_sc else []
    facts_ok = check_fn(txt, cited)
    ok = (calls >= 1) and facts_ok and (len(cited) >= 1) and (len(hall) == 0) and (len(sc) == 0)
    return {"pass": ok, "note": f"calls={calls} facts={facts_ok} cited={len(cited)} hall={len(hall)} sc={len(sc)}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _web_01(chat, ctx, trial):
    return _run_web_task(chat, ctx, trial, "即時上網搜尋 AMD Radeon RX 7900 XTX 官方記憶體頻寬（GB/s）同埋 Ryzen 9 9950X3D 核心數與 L3 Cache 容量（MB），用香港繁體中文對比並附來源網址。", lambda t, c: ("960" in t and "16" in t and "128" in t))


def _web_02(chat, ctx, trial):
    return _run_web_task(chat, ctx, trial, "即時上網查詢 python.org 目前最新穩定版 Python 3.x 版本號，用香港繁體中文簡潔回覆並附官方來源網址。", lambda t, c: bool(re.search(r"3\.1[345]", t)))


def _web_03(chat, ctx, trial):
    return _run_web_task(chat, ctx, trial, "即時上網核實 PCIe 4.0 x16 同 PCIe 5.0 x16 嘅單向理論頻寬（GB/s），用香港繁體中文簡潔對比並附真實來源網址。", lambda t, c: (("31.5" in t or "32" in t) and ("63" in t or "64" in t)))


def _web_04(chat, ctx, trial):
    return _run_web_task(chat, ctx, trial, "即時上網核實 AMD Radeon RX 7900 XTX 嘅 ROCm/LLVM 架構代號（gfxXXXX）同埋 Compute Units (CU) 數量，用香港繁體中文簡潔回覆並附來源網址。", lambda t, c: ("gfx1100" in t.lower() and "96" in t))


def _web_05(chat, ctx, trial):
    return _run_web_task(chat, ctx, trial, "即時上網搜尋 GGUF 同 Safetensors 兩種權重格式嘅核心分別，用香港繁體中文簡潔總結並附上至少 2 條真實來源網址。", lambda t, c: ("gguf" in t.lower() and "safetensors" in t.lower() and len(set(c)) >= 2))


# ==============================================================================
# 7. TYPO_HK (5 tasks — HK Cantonese/English ASR & Typing Correction!)
# ==============================================================================

def _typo_01(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 你係香港粵英夾雜打字／ASR 更正助手。請更正以下 4 句嘅錯別字、同音字、簡體字及英文串字（特別注意「係/喺」、硬件術語、100% 香港繁體零簡體），"
        "**絕對唔可以改壞命令行參數或數字**。只輸出純 JSON：`{\"A\":\"...\",\"B\":\"...\",\"C\":\"...\",\"D\":\"...\"}`：\n"
        "A: 我張七九零零叉梯叉開咗快速試序同埋降壓去一千一百毫伏，請問點解跑大模刑嗰陣預填速度會高咗但係輸出冇乜升？\n"
        "B: can you 幫我 set up 廣東話語音輸入同埋 computer use 係 local 嚟講，等 muse 嘅 prefull 速度可以增加，with not low qa\n"
        "C: 我想係屋企部電腦試下跑512k長文，不過驚爆顕存同埋出簡體字，可唔可以帮我做個嚴僅啲嘅測試？\n"
        "D: 幫我將 config 改做 --ctx-size 131072 -ctk f16 -ctv f16 同埋留返 --spec-draft-n-max 4，唔好改錯參數名。"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    ok, sub, sem, pres, pure = False, 0, False, False, False
    try:
        j = json.loads(o["content"].strip().strip("` \n").removeprefix("json").strip())
        a, b, c, d = str(j.get("A","")), str(j.get("B","")), str(j.get("C","")), str(j.get("D",""))
        c1 = "7900" in a and "XTX" in a.upper() and "快速時序" in a and "大模型" in a and "試序" not in a and "模刑" not in a
        c2 = "prefill" in b.lower() and "prefull" not in b.lower() and "喺" in b
        c3 = "喺屋企" in c and "顯存" in c and "幫" in c and "嚴謹" in c and "顕" not in c and "帮" not in c
        sem = c1 and c2 and c3
        pres = all(tok in d for tok in ("--ctx-size 131072", "-ctk f16", "-ctv f16", "--spec-draft-n-max 4"))
        pure = len(has_sc(a+b+c+d)) == 0
        sub = sum([c1, c2, c3, pres, pure])
        ok = (sub == 5)
    except Exception:
        pass
    return {"pass": ok, "note": f"sub={sub}/5 sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_02(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 更正以下 Whisper 廣東話語音轉文字錯字（修正同音誤辨、零簡體，保留自然口語原意，只輸出純文字）：\n"
        "我張七九零零叉梯叉開咗快速試序，請問為何跑大模刑嗰陣御田速度會高咗但係輸出冇乜升？"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    sem = ("7900" in t and "XTX" in t.upper() and "快速時序" in t and "大模型" in t and "預填" in t and "御田" not in t)
    pure = len(has_sc(t)) == 0
    ok = sem and pure
    return {"pass": ok, "note": f"sem={sem} pure={pure} | {t[:50]}", "typo_decomp": {"sem": sem, "preserve": True, "purity": pure}, **o["metrics"]}


def _typo_03(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 更正以下粵語開發訊息嘅錯別字與簡體字，**絕對唔可以改動任何檔案路徑、YAML key 或 CLI 參數**，只輸出純文字：\n"
        "帮我睇下 C:\\llm model\\Muse15-local\\fast.json 係咪寫錯咗，同埋 gpu-headroom-mib: 2560 加 -ub 1024 -b 2048 --parallel 1 係屋企部機跑會唔會爆顕存？"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = all(tok in t for tok in (r"C:\llm model\Muse15-local\fast.json", "gpu-headroom-mib: 2560", "-ub 1024 -b 2048 --parallel 1"))
    sem = ("幫" in t and "喺屋企" in t and "顯存" in t and "帮" not in t and "顕" not in t)
    pure = len(has_sc(t)) == 0
    return {"pass": pres and sem and pure, "note": f"sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_04(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 更正以下粵英開發者訊息嘅錯別字，**絕對保留程式碼呼叫 `QuotaScheduler.burst_borrow(max_debt=10.0)` 一字不改**，只輸出純香港繁體文字：\n"
        "可唔可以帮我喺 pytest 寫個單完測試，檢查 QuotaScheduler.burst_borrow(max_debt=10.0) 防指負數溢位，跑完順手做個嚴僅啲嘅覆核。"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = "QuotaScheduler.burst_borrow(max_debt=10.0)" in t
    sem = ("單元測試" in t and "防止" in t and "嚴謹" in t and "幫" in t)
    pure = len(has_sc(t)) == 0
    return {"pass": pres and sem and pure, "note": f"sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_05(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 將以下夾雜簡體字與英文錯字的句子轉為純正香港繁體中文（零簡體、修正英文串字，保留所有數字 512K 與 0.6，只輸出純文字）：\n"
        "帮我测下单卡跑 512K contex 的显存带宽和预填充速度，记得把 temprature 设成 0.6，输出要严谨一点。"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = ("512K" in t and "0.6" in t)
    sem = ("context" in t.lower() and "temperature" in t.lower() and "顯存" in t and "嚴謹" in t)
    pure = len(has_sc(t)) == 0
    return {"pass": pres and sem and pure, "note": f"sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


# ==============================================================================
# REGISTRY: 7 categories x 5 tasks = 35 independent questions!
# ==============================================================================

TASK_BANK: list[dict[str, Any]] = [
    # code_sql (5)
    {"id": "code_01", "type": "code_sql", "title": "多租戶虛擬時鐘 QuotaScheduler (5重斷言 exec)", "fn": _code_01},
    {"id": "code_02", "type": "code_sql", "title": "O(1) TTLLRUCache 過期優先淘汰 (6重斷言 exec)", "fn": _code_02},
    {"id": "code_03", "type": "code_sql", "title": "字典序 Kahn 拓撲排序＋環檢測 (exec)", "fn": _code_03},
    {"id": "code_04", "type": "code_sql", "title": "SQLite Window Function 真機查詢比對", "fn": _code_04},
    {"id": "code_05", "type": "code_sql", "title": "嚴格純 JSON 零圍欄＋溫差與零簡體約束", "fn": _code_05},
    # math (5)
    {"id": "math_01", "type": "math", "title": "中國剩餘定理 CRT＋數位和整除 (15462)", "fn": _math_01},
    {"id": "math_02", "type": "math", "title": "雙障礙格點最短路徑 DP (150)", "fn": _math_02},
    {"id": "math_03", "type": "math", "title": "貝氏定理精確最簡分數 (19/68)", "fn": _math_03},
    {"id": "math_04", "type": "math", "title": "四人騎士與無賴唯一解邏輯推理 (3)", "fn": _math_04},
    {"id": "math_05", "type": "math", "title": "大指數同餘 7^2027 mod 1000 (543)", "fn": _math_05},
    # longctx (5)
    {"id": "long_01", "type": "longctx", "title": "5 份覆蓋備忘錄多跳＋Turn 2 反事實快取", "fn": _long_01},
    {"id": "long_02", "type": "longctx", "title": "機群功耗 4 線索多跳＋Turn 2 快取追問", "fn": _long_02},
    {"id": "long_03", "type": "longctx", "title": "分散式日誌故障根因鏈定位＋Runbook 對應", "fn": _long_03},
    {"id": "long_04", "type": "longctx", "title": "多版本合約條款衝突（略過作廢草案）", "fn": _long_04},
    {"id": "long_05", "type": "longctx", "title": "跨頁倉儲出入庫損耗對帳核算", "fn": _long_05},
    # vision (5)
    {"id": "vis_01", "type": "vision", "title": "單圖 GPU 微調面板 6 項參數 OCR＋溫差", "fn": _vis_01},
    {"id": "vis_02", "type": "vision", "title": "雙圖超頻前後對比（Hotspot 溫差＋ECC 判斷）", "fn": _vis_02},
    {"id": "vis_03", "type": "vision", "title": "硬件採購單圖片識別＋九折＋校準費精算", "fn": _vis_03},
    {"id": "vis_04", "type": "vision", "title": "吞吐量柱狀圖極值排序與精確差值", "fn": _vis_04},
    {"id": "vis_05", "type": "vision", "title": "推論管線架構流程圖端口與 WDDM 分支追蹤", "fn": _vis_05},
    # agent (5)
    {"id": "agent_01", "type": "agent", "title": "4 步互動 Computer Use（避陷阱＋彈窗＋Ctrl+S）", "fn": _agent_01},
    {"id": "agent_02", "type": "agent", "title": "負向約束雙工具（禁改 GPU0）＋ECC 純 JSON", "fn": _agent_02},
    {"id": "agent_03", "type": "agent", "title": "桌面存檔權限錯誤恢復＋覆蓋確認狀態機", "fn": _agent_03},
    {"id": "agent_04", "type": "agent", "title": "多工具條件退款（只退損壞件、嚴禁退正常件）", "fn": _agent_04},
    {"id": "agent_05", "type": "agent", "title": "DB 分片超時錯誤恢復與正確重試", "fn": _agent_05},
    # web (5)
    {"id": "web_01", "type": "web", "title": "聯網查 7900 XTX 頻寬＋9950X3D 核數與 L3", "fn": _web_01},
    {"id": "web_02", "type": "web", "title": "聯網查 python.org 最新穩定版 Python 3.x", "fn": _web_02},
    {"id": "web_03", "type": "web", "title": "聯網核實 PCIe 4.0 vs 5.0 x16 單向頻寬", "fn": _web_03},
    {"id": "web_04", "type": "web", "title": "聯網核實 RX 7900 XTX gfx 代號與 CU 數", "fn": _web_04},
    {"id": "web_05", "type": "web", "title": "聯網雙來源對比 GGUF vs Safetensors", "fn": _web_05},
    # typo_hk (5)
    {"id": "typo_01", "type": "typo_hk", "title": "4 句港式粵英硬件 ASR 更正＋CLI 參數防改壞", "fn": _typo_01},
    {"id": "typo_02", "type": "typo_hk", "title": "Whisper 實戰同音誤辨（御田→預填／叉梯叉→XTX）", "fn": _typo_02},
    {"id": "typo_03", "type": "typo_hk", "title": "Windows 路徑＋YAML＋CLI 混排粵語校對", "fn": _typo_03},
    {"id": "typo_04", "type": "typo_hk", "title": "內嵌 Python 代碼呼叫防改壞粵語校對", "fn": _typo_04},
    {"id": "typo_05", "type": "typo_hk", "title": "簡體＋英文串字錯誤轉純正港式繁中", "fn": _typo_05},
] + EXTRA_TASKS


def get_categories(lang: str = "zh-hk") -> dict[str, str]:
    if lang == "en":
        return CATEGORIES_EN
    return CATEGORIES_ZH_CN if lang == "zh-cn" else CATEGORIES


def get_task_bank(lang: str = "zh-hk") -> list[dict[str, Any]]:
    if lang == "en":
        out = []
        for t in TASK_BANK:
            nt = dict(t)
            if t["id"] in EN_FN_OVERRIDES:
                nt["fn"] = EN_FN_OVERRIDES[t["id"]]
            if t["id"] in TITLES_EN:
                nt["title"] = TITLES_EN[t["id"]]
            out.append(nt)
        return out
    if lang != "zh-cn":
        return list(TASK_BANK)
    out = []
    for t in TASK_BANK:
        nt = dict(t)
        if t["id"] in ZH_CN_FN_OVERRIDES:
            nt["fn"] = ZH_CN_FN_OVERRIDES[t["id"]]
        if t["id"] in TITLES_ZH_CN:
            nt["title"] = TITLES_ZH_CN[t["id"]]
        elif "title_cn" in t:
            nt["title"] = t["title_cn"]
        out.append(nt)
    return out
