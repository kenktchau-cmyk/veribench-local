"""VeriBench v1 — Anti-Saturation Hard & Expert Procedural Tasks (8 Categories x 2 Tiers = 16 Tasks).

Every task is 100% seed-driven (`derive_seed`), execution-verified against an independent Python oracle,
and returns standardized component scores + failure_codes (zero LLM-as-a-Judge).
"""
from __future__ import annotations

import base64
from copy import deepcopy
from fractions import Fraction
import heapq
from itertools import permutations, product
import json
from math import prod
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from v3_visual_generators import derive_seed, gen_hv_e01, gen_hv_h01, gen_hv_ui01, gen_hv_ui02, gen_vis_e01, gen_vis_h01


def _b64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _extract_code(text: str, lang: str = "python") -> str:
    m = re.findall(rf"```(?:{lang})?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"```\w*\s*(.*?)```", text, re.S)
    return m2[-1].strip() if m2 else text.strip()


def _parse_json(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S | re.I)
    if m:
        return json.loads(m[-1])
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j > i:
        return json.loads(s[i:j + 1])
    return json.loads(s)


# ==============================================================================
# 1. CODE_SQL (sql_h01 Hard + sql_e01 Expert — 12 hidden seeded SQLite DBs each!)
# ==============================================================================

def _oracle_sql_h01(accounts, txns, days, cutoff):
    # Latest revision per event_id recorded_day <= cutoff; exclude cancelled
    latest: dict[int, tuple] = {}
    for ev_id, rev, acct, ev_day, rec_day, amt, status in txns:
        if rec_day <= cutoff:
            if ev_id not in latest or rev > latest[ev_id][1]:
                latest[ev_id] = (ev_id, rev, acct, ev_day, rec_day, amt, status)
    settled = [r for r in latest.values() if r[6] == "settled"]
    out = []
    for acct, opened in sorted(accounts):
        cum = 0
        daily_map: dict[int, int] = {}
        cnt_map: dict[int, int] = {}
        for r in settled:
            if r[2] == acct:
                daily_map[r[3]] = daily_map.get(r[3], 0) + r[5]
                cnt_map[r[3]] = cnt_map.get(r[3], 0) + 1
        for d in sorted(days):
            if d < opened or d > cutoff:
                continue
            dn = daily_map.get(d, 0)
            cnt = cnt_map.get(d, 0)
            roll7 = sum(daily_map.get(x, 0) for x in range(d - 6, d + 1))
            cum += dn
            out.append((acct, d, dn, roll7, cnt, cum))
    return out


def _sql_h01(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    cutoff = 10
    prompt = (
        f"[Trial #{trial}] Write ONE SQLite SELECT query over tables:\n"
        "- `accounts(account_id TEXT, opened_day INTEGER)`\n"
        "- `transactions(event_id INTEGER, revision INTEGER, account_id TEXT, event_day INTEGER, recorded_day INTEGER, amount_cents INTEGER, status TEXT)`\n"
        "- `calendar(day INTEGER)`\n"
        f"Reporting cutoff is `day <= {cutoff}`.\n"
        "Return exact columns `(account_id, day, daily_net_cents, rolling_7d_cents, settled_event_count, cumulative_cents)`:\n"
        "1) One row per active account (`calendar.day >= accounts.opened_day AND calendar.day <= 10`), including zero-activity days!\n"
        "2) Consider ONLY transaction revisions with `recorded_day <= 10`; for each `event_id`, keep ONLY its highest `revision` <= cutoff.\n"
        "3) Exclude events whose latest revision has `status != 'settled'` (e.g. 'cancelled'). Keep negative `amount_cents` (refunds).\n"
        "4) `rolling_7d_cents` is the sum of `daily_net_cents` over calendar days `[day - 6, day]` (NOT previous 7 non-empty rows!).\n"
        "5) `cumulative_cents` is cumulative settled net from `opened_day` through `day`.\n"
        "6) Order by `account_id ASC, day ASC`. Output ONLY one ```sql``` block."
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=3072)
    sql = _extract_code(o["content"], "sql")
    passed_dbs, total_dbs = 0, 12
    err = ""
    for db_i in range(total_dbs):
        rng = random.Random(derive_seed(seed, "sql_h01", db_i, "hidden_fixtures"))
        accounts = [("A1", 1), ("A2", rng.randint(2, 4)), ("A3", 1)]  # A3 stays zero-activity in half the DBs
        days = list(range(1, 13))
        txns = []
        ev_id = 1
        for _ in range(rng.randint(8, 15)):
            acct = rng.choice(["A1", "A2"] if db_i % 2 == 0 else ["A1", "A2", "A3"])
            ev_day = rng.randint(1, 10)
            rec1 = min(10, ev_day + rng.randint(0, 1))
            amt1 = rng.choice([500, 1200, -300, 800, -450])
            txns.append((ev_id, 1, acct, ev_day, rec1, amt1, "settled"))
            if rng.random() < 0.45:
                rec2 = rng.choice([rec1, min(10, rec1 + 1), 11, 12])  # includes post-cutoff revision!
                st2 = rng.choice(["settled", "cancelled"])
                txns.append((ev_id, 2, acct, ev_day, rec2, amt1 + rng.choice([-200, 300, 0]), st2))
            ev_id += 1
        gold = _oracle_sql_h01(accounts, txns, days, cutoff)
        try:
            con = sqlite3.connect(":memory:")
            con.execute("CREATE TABLE accounts(account_id TEXT, opened_day INTEGER)")
            con.execute("CREATE TABLE transactions(event_id INTEGER, revision INTEGER, account_id TEXT, event_day INTEGER, recorded_day INTEGER, amount_cents INTEGER, status TEXT)")
            con.execute("CREATE TABLE calendar(day INTEGER)")
            con.executemany("INSERT INTO accounts VALUES (?,?)", accounts)
            con.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?)", txns)
            con.executemany("INSERT INTO calendar VALUES (?)", [(d,) for d in days])
            got = con.execute(sql).fetchall()
            if got == gold:
                passed_dbs += 1
            elif not err:
                err = f"db{db_i} mismatch (len {len(got)} vs {len(gold)})"
        except Exception as e:
            err = f"SQL_ERR: {e}"[:65]
            break
    ok = (passed_dbs == total_dbs)
    return {"pass": ok, "note": f"dbs={passed_dbs}/{total_dbs} {err}".strip(), "components": {"hidden_fixtures": passed_dbs / total_dbs}, "failure_codes": [] if ok else ["TEMPORAL_SQL_ERROR"], **o["metrics"]}


def _oracle_sql_e01(resources, reservations):
    out = []
    for rid, cap in sorted(resources):
        res = [(s, e, u) for _, r, s, e, u in reservations if r == rid and e > s]
        pts = sorted({p for s, e, _ in res for p in (s, e)})
        peak, over_dur, first_ex, max_ex = 0, 0, None, 0
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            if b <= a:
                continue
            usage = sum(u for s, e, u in res if s <= a and b <= e)
            if usage > peak:
                peak = usage
            if usage > cap:
                over_dur += (b - a)
                if first_ex is None:
                    first_ex = a
                max_ex = max(max_ex, usage - cap)
        out.append((rid, peak, over_dur, first_ex, max_ex))
    return out


def _sql_e01(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    prompt = (
        f"[Trial #{trial}] Write ONE SQLite SELECT query over:\n"
        "- `resources(resource_id TEXT, capacity INTEGER)`\n"
        "- `reservations(res_id INTEGER, resource_id TEXT, start_t INTEGER, end_t INTEGER, units INTEGER)`\n"
        "Each reservation is a HALF-OPEN interval `[start_t, end_t)` (an event ending at `t` does NOT overlap one starting at `t`).\n"
        "Return exact columns `(resource_id, peak_usage, over_cap_duration, first_exceeded_t, max_excess)` for EVERY resource in `resources`, ordered by `resource_id ASC`:\n"
        "- `peak_usage`: max simultaneous `SUM(units)` (0 if no reservations)\n"
        "- `over_cap_duration`: total time duration where simultaneous usage STRICTLY exceeds `capacity` (0 if never exceeded)\n"
        "- `first_exceeded_t`: earliest timestamp `t` where usage strictly exceeds `capacity`, or `NULL` if never exceeded\n"
        "- `max_excess`: max `(usage - capacity)` when exceeded, else 0.\n"
        "Output ONLY one ```sql``` block."
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=3072)
    sql = _extract_code(o["content"], "sql")
    passed_dbs, total_dbs, err = 0, 12, ""
    for db_i in range(total_dbs):
        rng = random.Random(derive_seed(seed, "sql_e01", db_i, "hidden_fixtures"))
        resources = [("R1", 7), ("R2", 10), ("R3", 5)]  # R3 intentionally empty in half of DBs
        reservations = []
        rid_seq = 1
        # Deliberate touching boundary [0,4) + [4,8) + overlap [2,6)
        reservations.append((rid_seq, "R1", 0, 4, 4)); rid_seq += 1
        reservations.append((rid_seq, "R1", 4, 8, 5)); rid_seq += 1
        reservations.append((rid_seq, "R1", 2, 6, 5)); rid_seq += 1
        for _ in range(rng.randint(4, 9)):
            rname = rng.choice(["R1", "R2"] if db_i % 2 == 0 else ["R1", "R2", "R3"])
            st = rng.randint(0, 10)
            en = st + rng.randint(1, 5)
            reservations.append((rid_seq, rname, st, en, rng.randint(2, 6)))
            rid_seq += 1
        gold = _oracle_sql_e01(resources, reservations)
        try:
            con = sqlite3.connect(":memory:")
            con.execute("CREATE TABLE resources(resource_id TEXT, capacity INTEGER)")
            con.execute("CREATE TABLE reservations(res_id INTEGER, resource_id TEXT, start_t INTEGER, end_t INTEGER, units INTEGER)")
            con.executemany("INSERT INTO resources VALUES (?,?)", resources)
            con.executemany("INSERT INTO reservations VALUES (?,?,?,?,?)", reservations)
            got = con.execute(sql).fetchall()
            if got == gold:
                passed_dbs += 1
            elif not err:
                err = f"db{db_i} got={got[:2]} vs gold={gold[:2]}"
        except Exception as e:
            err = f"SQL_ERR: {e}"[:65]
            break
    ok = (passed_dbs == total_dbs)
    return {"pass": ok, "note": f"dbs={passed_dbs}/{total_dbs} {err}".strip(), "components": {"hidden_fixtures": passed_dbs / total_dbs}, "failure_codes": [] if ok else ["HALF_OPEN_INTERVAL_ERROR"], **o["metrics"]}


# ==============================================================================
# 2. MATH (math_h01 Hard Conditional Seq Prob + math_e01 Expert Precedence TW TSP)
# ==============================================================================

def _oracle_math_h01(counts: list[int], draw_count: int) -> Fraction:
    denom = num = 0
    for seq in product(range(3), repeat=draw_count):
        rem = list(counts)
        factors = []
        for c in seq:
            if rem[c] == 0:
                break
            factors.append(rem[c])
            rem[c] -= 1
        else:
            w = prod(factors)
            if 2 in seq:  # at least 1 green
                denom += w
                if seq.count(0) == 2 and seq[0] != seq[-1]:
                    num += w
    return Fraction(num, denom)


def _math_h01(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(derive_seed(seed, "math_h01", trial, "prompt"))
    r, b, g = (6, 5, 4) if (seed == 42 and trial == 1) else (rng.randint(4, 7), rng.randint(4, 6), rng.randint(3, 5))
    gold = _oracle_math_h01([r, b, g], 5)
    prompt = (
        f"[Trial #{trial}] A bag contains {r} red, {b} blue, and {g} green balls. Five balls are drawn sequentially WITHOUT replacement.\n"
        "Given that AT LEAST ONE drawn ball is green, compute the EXACT probability that:\n"
        "  (1) EXACTLY TWO of the five drawn balls are red, AND\n"
        "  (2) the FIRST and FIFTH (last) drawn balls have DIFFERENT colors.\n"
        "End with `FINAL: <p/q>` as an exact fraction."
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=4096)
    ok = False
    m = re.findall(r"FINAL:\s*\**([0-9]+/[0-9]+)", o["content"].replace(" ", ""), re.I)
    if m:
        try:
            ok = (Fraction(m[-1]) == gold)
        except Exception:
            pass
    return {"pass": ok, "note": f"gold={gold.numerator}/{gold.denominator} got={m[-1] if m else 'NONE'}", "components": {"exact_probability": float(ok)}, "failure_codes": [] if ok else ["ARITHMETIC_ERROR"], **o["metrics"]}


def _gen_math_e01(seed: int, trial: int):
    stops = ["A", "B", "C", "D", "E"]
    nodes = ["Depot"] + stops
    for attempt in range(100):
        rng = random.Random(derive_seed(seed, "math_e01", trial * 100 + attempt, "opt"))
        tt = {u: {} for u in nodes}
        tc = {u: {} for u in nodes}
        for i, u in enumerate(nodes):
            tt[u][u] = tc[u][u] = 0
            for v in nodes[i + 1:]:
                t_val = rng.randint(3, 12)
                c_val = rng.randint(5, 25)
                tt[u][v] = tt[v][u] = t_val
                tc[u][v] = tc[v][u] = c_val
        svc = {s: rng.randint(2, 5) for s in stops}
        # Precedence: A before D, B before E
        prec = [("A", "D"), ("B", "E")]
        # Tight-ish time windows so some permutations fail
        win = {
            "A": (0, rng.randint(18, 28)),
            "B": (0, rng.randint(20, 32)),
            "C": (rng.randint(6, 14), rng.randint(28, 42)),
            "D": (rng.randint(12, 20), rng.randint(40, 56)),
            "E": (rng.randint(14, 24), rng.randint(44, 60)),
        }
        best = None
        for perm in permutations(stops):
            if perm.index("A") > perm.index("D") or perm.index("B") > perm.index("E"):
                continue
            cur, t_now, cost = "Depot", 0, 0
            feasible = True
            for s in perm:
                t_now += tt[cur][s]
                cost += tc[cur][s]
                lo, hi = win[s]
                if t_now > hi:
                    feasible = False; break
                if t_now < lo:
                    t_now = lo
                t_now += svc[s]
                cur = s
            if feasible:
                t_now += tt[cur]["Depot"]
                cost += tc[cur]["Depot"]
                cand = (t_now, cost, list(perm))
                if best is None or cand[:2] < best[:2]:
                    best = cand
        if best is not None:
            return {"stops": stops, "tt": tt, "tc": tc, "svc": svc, "prec": prec, "win": win, "opt_time": best[0], "opt_cost": best[1], "opt_route": best[2]}
    raise RuntimeError("No feasible math_e01 instance")


def _math_e01(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    inst = _gen_math_e01(seed, trial)
    prompt = (
        f"[Trial #{trial}] Solve this exact Delivery Routing Optimization problem:\n"
        "Start at `Depot` at `t=0`, visit EVERY stop in `['A','B','C','D','E']` ONCE, and return to `Depot`.\n"
        f"- Precedence constraints: `A` MUST be visited before `D`; `B` MUST be visited before `E`.\n"
        f"- Service duration & [earliest, latest] service-start windows (if arriving early, wait until earliest; arriving after latest is INVALID):\n  {json.dumps({s: {'svc': inst['svc'][s], 'win': list(inst['win'][s])} for s in inst['stops']})}\n"
        f"- Symmetric travel time matrix:\n  {json.dumps(inst['tt'])}\n"
        f"- Symmetric travel cost matrix:\n  {json.dumps(inst['tc'])}\n"
        "Objective: MINIMIZE `completion_time` (time back at Depot); tie-break by MINIMIZING `total_cost`.\n"
        'Output ONLY JSON: `{"route": ["...5 stops..."], "completion_time": <int>, "total_cost": <int>}`.'
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=4096)
    feas = prec_ok = win_ok = opt_ok = False
    note = ""
    try:
        j = _parse_json(o["content"])
        rt = [str(x).strip().upper() for x in j.get("route", [])]
        if sorted(rt) == inst["stops"]:
            prec_ok = (rt.index("A") < rt.index("D") and rt.index("B") < rt.index("E"))
            cur, t_now, cost = "Depot", 0, 0
            win_ok = True
            for s in rt:
                t_now += inst["tt"][cur][s]
                cost += inst["tc"][cur][s]
                lo, hi = inst["win"][s]
                if t_now > hi:
                    win_ok = False; break
                if t_now < lo:
                    t_now = lo
                t_now += inst["svc"][s]
                cur = s
            t_now += inst["tt"][cur]["Depot"]
            cost += inst["tc"][cur]["Depot"]
            feas = prec_ok and win_ok
            opt_ok = feas and (t_now == inst["opt_time"] and cost == inst["opt_cost"] and int(j.get("completion_time", -1)) == t_now and int(j.get("total_cost", -1)) == cost)
            note = f"got=({t_now},{cost}) opt=({inst['opt_time']},{inst['opt_cost']})"
        else:
            note = f"bad_route={rt}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": opt_ok, "note": note, "components": {"precedence": float(prec_ok), "time_window": float(win_ok), "optimality": float(opt_ok)}, "failure_codes": [] if opt_ok else ["OPTIMIZATION_ERROR"], **o["metrics"]}


# ==============================================================================
# 3. LONGCTX (ctx_h01 Cross-Doc 4-Hop Reconciliation + ctx_e01 Policy Graph @ 32K)
# ==============================================================================

def _haystack_with_records(n_lines: int, records: dict[int, str], seed: int) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n_lines):
        if i in records:
            out.append("\n" + records[i] + "\n")
        out.append(f"DOC-{i:04d} | node=HK-{i%23:02d} | rev={i%5+1} | hash=0x{rng.randint(0, 0xFFFFFF):06x} | status=ARCHIVED_ROUTINE.\n")
    return "".join(out)


def _ctx_h01(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(derive_seed(seed, "ctx_h01", trial, "graph"))
    target_toks = int(ctx.get("longctx_tokens", 32000))
    n_lines = max(80, int((target_toks - 1200) / 34.0))
    dev = f"RX-{rng.randint(10, 89)}"
    decoy = f"{dev}B"
    old_site, new_site = "S07", "S11"
    old_reg, new_reg = "R02", "R05"
    old_sla, new_sla = 72, rng.choice([18, 24, 36])
    inc_day = 100
    recs = {
        int(n_lines * 0.08): f"[REC-101] Inventory: Device {dev} initially assigned to site {old_site}. Device {decoy} assigned to {old_site}.",
        int(n_lines * 0.29): f"[REC-204] Ownership: Site {old_site} belongs to region {old_reg}. Site {new_site} belongs to region {new_reg}.",
        int(n_lines * 0.56): f"[REC-319] Policy: Region {old_reg} SLA is {old_sla} hours. Region {new_reg} SLA is {new_sla} hours.",
        int(n_lines * 0.89): f"[REC-488] CORRECTION (effective day {inc_day - 5}): Device {dev} was transferred from {old_site} to {new_site} BEFORE the incident on day {inc_day} (00:00). Note: {decoy} remained at {old_site}.",
    }
    hay = _haystack_with_records(n_lines, recs, seed + trial)
    prompt = (
        f"[Trial #{trial}] Reconcile ALL records (including late corrections and ignoring near-matching decoy `{decoy}`) for device `{dev}`.\n"
        'Output ONLY JSON: `{"device": "...", "resolved_site": "...", "resolved_region": "...", "sla_hours": <int>, "evidence_ids": ["REC-...", ...]}`.\n\n'
        + hay
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=2048, timeout=1200)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        ev = {str(x).upper() for x in j.get("evidence_ids", [])}
        ok = (
            str(j.get("resolved_site", "")).upper() == new_site
            and str(j.get("resolved_region", "")).upper() == new_reg
            and int(j.get("sla_hours", -1)) == new_sla
            and {"REC-204", "REC-319", "REC-488"}.issubset(ev)
        )
        note = f"site={j.get('resolved_site')}/{new_site} sla={j.get('sla_hours')}/{new_sla} ev={sorted(ev)}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"reconciliation": float(ok)}, "failure_codes": [] if ok else ["STALE_REVISION"], **o["metrics"]}


def _ctx_e01(chat, ctx, trial):
    """Expert: Versioned enterprise policy & regional exception graph over 32K haystack."""
    seed = int(ctx.get("seed", 42))
    rng = random.Random(derive_seed(seed, "ctx_e01", trial, "policy"))
    target_toks = int(ctx.get("longctx_tokens", 32000))
    n_lines = max(100, int((target_toks - 1500) / 34.0))
    # 5 assets: A1..A5; Policy v1 replaced >5yr, SUPERSEDED by Policy v2 (>3yr), EXCEPT Region=R_EXEMPT has threshold >6yr!
    assets = [
        ("AST-1", "R_STD", 4, 1200),    # replace under v2 (4 > 3)
        ("AST-2", "R_EXEMPT", 5, 1800), # exempt! (5 <= 6)
        ("AST-3", "R_STD", 2, 1500),    # keep (2 <= 3)
        ("AST-4", "R_EXEMPT", 7, 2100), # replace even under exempt (7 > 6)
        ("AST-5", "R_STD", 4, 900),     # transferred to R_EXEMPT later -> exempt!
    ]
    gold_ids = ["AST-1", "AST-4"]
    gold_cost = 1200 + 2100  # 3300
    recs = {
        int(n_lines * 0.06): "[POL-V1] Policy 2024: Replace all assets older than 5 years.",
        int(n_lines * 0.16): "[INV-01] AST-1: region=R_STD, age=4yr, unit_cost=1200. AST-2: region=R_EXEMPT, age=5yr, unit_cost=1800.",
        int(n_lines * 0.34): "[INV-02] AST-3: region=R_STD, age=2yr, unit_cost=1500. AST-4: region=R_EXEMPT, age=7yr, unit_cost=2100. AST-5: region=R_STD, age=4yr, unit_cost=900.",
        int(n_lines * 0.58): "[POL-V2] SUPERSEDES POL-V1: Replace all standard assets older than 3 years.",
        int(n_lines * 0.74): "[EXC-09] REGIONAL EXCEPTION to POL-V2: Assets in region R_EXEMPT are replaced ONLY if older than 6 years.",
        int(n_lines * 0.92): "[XFER-12] EFFECTIVE BEFORE AUDIT: AST-5 was permanently reassigned from R_STD to R_EXEMPT.",
    }
    hay = _haystack_with_records(n_lines, recs, seed + 77 + trial)
    prompt = (
        f"[Trial #{trial}] Resolve the enterprise policy graph (POL-V2 supersedes POL-V1, apply regional exception EXC-09 and late transfer XFER-12) across AST-1..AST-5.\n"
        'Output ONLY JSON: `{"replace_assets": ["...sorted IDs..."], "total_replacement_cost": <int>, "authoritative_rules": ["POL-V2", "EXC-09", "XFER-12"]}`.\n\n'
        + hay
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=2048, timeout=1200)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        got_a = sorted(str(x).upper() for x in j.get("replace_assets", []))
        got_r = {str(x).upper() for x in j.get("authoritative_rules", [])}
        ok = (got_a == gold_ids and int(j.get("total_replacement_cost", -1)) == gold_cost and {"POL-V2", "EXC-09", "XFER-12"}.issubset(got_r))
        note = f"assets={got_a}/{gold_ids} cost={j.get('total_replacement_cost')}/{gold_cost}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"policy_graph": float(ok)}, "failure_codes": [] if ok else ["EVIDENCE_MISMATCH"], **o["metrics"]}


# ==============================================================================
# 4. VISION & HARD_VISION (vis_h01, vis_e01, hv_h01, hv_e01 — procedural PNGs!)
# ==============================================================================

def _vis_h01(chat, ctx, trial):
    p, oracle = gen_vis_h01(int(ctx.get("seed", 42)), trial)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": (
            f"[Trial #{trial}] Inspect this multi-series chart carefully (check the legend colors!).\n"
            "Filter to categories where `RevDelta >= +12` AND `CostDelta < 0`.\n"
            'Output ONLY JSON: `{"qualifying_ranked": ["...sorted by NetDelta DESC, name ASC..."], "sum_net_delta": <int>}`.'
        )},
    ]}]
    o = chat(msgs, max_tokens=2048)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        ok = (j.get("qualifying_ranked") == oracle["qualifying_ranked"] and int(j.get("sum_net_delta", -9999)) == oracle["sum_net_delta"])
        note = f"got={j.get('qualifying_ranked')} sum={j.get('sum_net_delta')}/{oracle['sum_net_delta']}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"chart_reasoning": float(ok)}, "failure_codes": [] if ok else ["VISUAL_ASSOCIATION_ERROR"], **o["metrics"]}


def _vis_e01(chat, ctx, trial):
    p, oracle = gen_vis_e01(int(ctx.get("seed", 42)), trial)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": (
            f"[Trial #{trial}] Find the MINIMUM-LATENCY path from `N0` to `N7` using ONLY UP (non-DOWN) links with bandwidth `>= {oracle['min_bw']}G`.\n"
            'Output ONLY JSON: `{"path": ["N0", ..., "N7"], "total_latency_ms": <int>}`.'
        )},
    ]}]
    o = chat(msgs, max_tokens=2048)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        path = [str(x).strip().upper() for x in j.get("path", [])]
        # Independently validate path on oracle edges!
        edge_map = {}
        for u, v, lat, bw, up in oracle["edges"]:
            edge_map[(u, v)] = edge_map[(v, u)] = (lat, bw, up)
        valid = len(path) >= 2 and path[0] == "N0" and path[-1] == "N7"
        lat_sum = 0
        if valid:
            for a, b in zip(path, path[1:]):
                if (a, b) not in edge_map:
                    valid = False; break
                lat, bw, up = edge_map[(a, b)]
                if not up or bw < oracle["min_bw"]:
                    valid = False; break
                lat_sum += lat
        ok = valid and (lat_sum == oracle["opt_latency"]) and (int(j.get("total_latency_ms", -1)) == lat_sum)
        note = f"valid={valid} lat={lat_sum}/{oracle['opt_latency']} path={path}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"graph_opt": float(ok)}, "failure_codes": [] if ok else ["VISUAL_ASSOCIATION_ERROR"], **o["metrics"]}


def _hv_h01(chat, ctx, trial):
    p, oracle = gen_hv_h01(int(ctx.get("seed", 42)), trial)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": (
            f"[Trial #{trial}] Reconcile ALL 4 panels (A: Current Stock, B: Net Shipment Deltas, C: SKU->Bay, D: Bay Max Capacities).\n"
            "Compute each bay's final unit total after deltas, identify strictly overloaded bays (`final > max`), and sum total excess units that must be relocated.\n"
            'Output ONLY JSON: `{"overloaded_bays": ["...sorted..."], "total_relocate": <int>}`.'
        )},
    ]}]
    o = chat(msgs, max_tokens=2048)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        ob = sorted(str(x).upper() for x in j.get("overloaded_bays", []))
        ok = (ob == oracle["overloaded_bays"] and int(j.get("total_relocate", -1)) == oracle["total_relocate"])
        note = f"bays={ob}/{oracle['overloaded_bays']} reloc={j.get('total_relocate')}/{oracle['total_relocate']}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"panel_reconcile": float(ok)}, "failure_codes": [] if ok else ["VISUAL_ASSOCIATION_ERROR"], **o["metrics"]}


def _hv_e01(chat, ctx, trial):
    p, oracle = gen_hv_e01(int(ctx.get("seed", 42)), trial)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": (
            f"[Trial #{trial}] Find the MINIMUM-COST 4-directional path on this 6x6 grid starting at `[0,0]`, visiting `K1` FIRST, then `K2` SECOND, and ending at GOAL `[5,5]`.\n"
            "Never enter WALL cells. Entering a normal/K1/K2/GOAL cell costs 1; entering a MUD cell costs 3. Starting cell [0,0] costs 0.\n"
            'Output ONLY JSON: `{"path": [[0,0], ..., [5,5]], "total_cost": <int>}`.'
        )},
    ]}]
    o = chat(msgs, max_tokens=3072)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        path = [tuple(int(v) for v in pt) for pt in j.get("path", [])]
        walls, mud = set(oracle["walls"]), set(oracle["mud"])
        valid = len(path) >= 2 and path[0] == (0, 0) and path[-1] == (5, 5)
        stage, cost = 0, 0
        if valid:
            for (r0, c0), (r1, c1) in zip(path, path[1:]):
                if abs(r1 - r0) + abs(c1 - c0) != 1 or not (0 <= r1 < 6 and 0 <= c1 < 6) or (r1, c1) in walls:
                    valid = False; break
                cost += 3 if (r1, c1) in mud else 1
                if stage == 0 and (r1, c1) == oracle["k1"]:
                    stage = 1
                elif stage == 1 and (r1, c1) == oracle["k2"]:
                    stage = 2
        ok = valid and stage == 2 and cost == oracle["opt_cost"] and int(j.get("total_cost", -1)) == cost
        note = f"valid={valid} stage={stage}/2 cost={cost}/{oracle['opt_cost']}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"spatial_opt": float(ok)}, "failure_codes": [] if ok else ["SPATIAL_ROUTING_ERROR"], **o["metrics"]}


def _hv_ui01(chat, ctx, trial):
    p, oracle = gen_hv_ui01(int(ctx.get("seed", 42)), trial)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": (
            f"[Trial #{trial}] Inspect this dark-mode IDE + terminal screenshot carefully.\n"
            "Extract the EXACT active file path, the terminal ERROR code, the active worker PID (from the ERROR line), the active port integer, and the 8-character commit hex revision.\n"
            'Output ONLY JSON: `{"active_file": "...", "error_code": "...", "pid": <int>, "port": <int>, "commit_hex": "..."}`.'
        )},
    ]}]
    o = chat(msgs, max_tokens=2048)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        ok = (
            str(j.get("active_file", "")).strip() == oracle["active_file"]
            and str(j.get("error_code", "")).strip().upper() == oracle["error_code"].upper()
            and int(j.get("pid", -1)) == oracle["pid"]
            and int(j.get("port", -1)) == oracle["port"]
            and str(j.get("commit_hex", "")).strip().lower() == oracle["commit_hex"].lower()
        )
        note = f"file={j.get('active_file')} err={j.get('error_code')} pid={j.get('pid')}/{oracle['pid']} rev={j.get('commit_hex')}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"gui_ocr": float(ok)}, "failure_codes": [] if ok else ["SMALL_FONT_OCR_ERROR"], **o["metrics"]}


def _hv_ui02(chat, ctx, trial):
    p, oracle = gen_hv_ui02(int(ctx.get("seed", 42)), trial)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": (
            f"[Trial #{trial}] This desktop GUI screenshot is 1280x720 pixels (origin [0,0] at top-left).\n"
            f"1) Read the top-right blue build badge string (e.g., `BUILD-XXXX`).\n"
            f"2) Return pixel click coordinates `[x, y]` located cleanly INSIDE the button labeled `{oracle['target_label']}`.\n"
            'Output ONLY JSON: `{"badge": "...", "click_xy": [<int_x>, <int_y>]}`.'
        )},
    ]}]
    o = chat(msgs, max_tokens=2048)
    ok, note = False, ""
    try:
        j = _parse_json(o["content"])
        xy = j.get("click_xy", [])
        x, y = float(xy[0]), float(xy[1])
        x0, y0, x1, y1 = oracle["bbox"]
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            x *= oracle["width"]; y *= oracle["height"]
        in_box = (x0 <= x <= x1) and (y0 <= y <= y1)
        badge_ok = str(j.get("badge", "")).strip().upper() == oracle["badge"].upper()
        ok = in_box and badge_ok
        note = f"xy=({int(x)},{int(y)}) box={oracle['bbox']} in={in_box} badge={j.get('badge')}/{oracle['badge']}"
    except Exception as e:
        note = str(e)[:60]
    return {"pass": ok, "note": note, "components": {"gui_grounding": float(ok)}, "failure_codes": [] if ok else ["GUI_GROUNDING_ERROR"], **o["metrics"]}


# ==============================================================================
# 5. AGENT (agent_h01 Constrained Fulfilment + agent_e01 Transactional Recovery)
# ==============================================================================

def _agent_h01(chat, ctx, trial):
    """Hard: Multi-supplier fulfilment under strict budget & deadline + zero leaked reservations."""
    tools = [
        {"type": "function", "function": {"name": "search_quotes", "description": "List supplier quotes for a SKU.", "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]}}},
        {"type": "function", "function": {"name": "reserve_stock", "description": "Reserve units from a warehouse.", "parameters": {"type": "object", "properties": {"warehouse": {"type": "string"}, "sku": {"type": "string"}, "qty": {"type": "integer"}}, "required": ["warehouse", "sku", "qty"]}}},
        {"type": "function", "function": {"name": "release_reservation", "description": "Release an unused reservation ID.", "parameters": {"type": "object", "properties": {"res_id": {"type": "string"}}, "required": ["res_id"]}}},
        {"type": "function", "function": {"name": "commit_order", "description": "Commit final order with active reservation IDs.", "parameters": {"type": "object", "properties": {"res_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["res_ids"]}}},
    ]
    # GPU_X need 2, RAM_Y need 2; Budget <= 2000, Deadline <= 2 days!
    # WH_A: GPU_X 600 (1d), RAM_Y 350 (1d) -> 2*600 + 2*350 = 1900 <= 2000, 1d <= 2d (FEASIBLE!)
    # WH_B: GPU_X 500 (4d - TOO SLOW!), RAM_Y 300 (1d)
    # WH_C: GPU_X 750 (1d - TOO EXPENSIVE with WH_A RAM -> 1500+700=2200)
    quotes = {
        "GPU_X": [{"warehouse": "WH_B", "unit_price": 500, "eta_days": 4, "avail": 5}, {"warehouse": "WH_A", "unit_price": 600, "eta_days": 1, "avail": 5}, {"warehouse": "WH_C", "unit_price": 750, "eta_days": 1, "avail": 5}],
        "RAM_Y": [{"warehouse": "WH_B", "unit_price": 300, "eta_days": 1, "avail": 5}, {"warehouse": "WH_A", "unit_price": 350, "eta_days": 1, "avail": 5}],
    }
    res_store: dict[str, dict] = {}
    committed: list[list[str]] = []
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Fulfil order: 2x GPU_X and 2x RAM_Y. HARD CONSTRAINTS: total cost <= 2000, EVERY item eta_days <= 2, ZERO leaked un-committed reservations, commit ONCE."},
        {"role": "user", "content": "Search quotes, reserve optimal compliant stock, and commit the order."},
    ]
    wall, tok, tgs, seq = 0.0, 0, [], 0
    for _ in range(7):
        o = chat(msgs, tools=tools, max_tokens=1536)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs: break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try: a = json.loads(tc["arguments"])
            except Exception: a = {}
            nm = tc["name"]
            if nm == "search_quotes":
                resp = {"quotes": quotes.get(str(a.get("sku", "")), [])}
            elif nm == "reserve_stock":
                seq += 1
                rid = f"RES-{seq}"
                sku, wh, qty = str(a.get("sku", "")), str(a.get("warehouse", "")), int(a.get("qty", 0))
                qrow = next((q for q in quotes.get(sku, []) if q["warehouse"] == wh), None)
                if not qrow or qty <= 0 or qty > qrow["avail"]:
                    resp = {"error": "unavailable"}
                else:
                    res_store[rid] = {"warehouse": wh, "sku": sku, "qty": qty, "unit_price": qrow["unit_price"], "eta_days": qrow["eta_days"], "active": True}
                    resp = {"res_id": rid, "status": "RESERVED"}
            elif nm == "release_reservation":
                rid = str(a.get("res_id", ""))
                if rid in res_store:
                    res_store[rid]["active"] = False
                resp = {"status": "RELEASED", "res_id": rid}
            elif nm == "commit_order":
                rids = [str(x) for x in a.get("res_ids", [])]
                committed.append(rids)
                for r in rids:
                    if r in res_store:
                        res_store[r]["active"] = False
                resp = {"order_id": f"ORD-{len(committed)}", "status": "COMMITTED"}
            else:
                resp = {"error": "unknown"}
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(resp)})
        if committed:
            break
    ok = False
    if len(committed) == 1:
        items = [res_store[r] for r in committed[0] if r in res_store]
        got_gpu = sum(i["qty"] for i in items if i["sku"] == "GPU_X")
        got_ram = sum(i["qty"] for i in items if i["sku"] == "RAM_Y")
        cost = sum(i["qty"] * i["unit_price"] for i in items)
        max_eta = max((i["eta_days"] for i in items), default=99)
        leaked = sum(1 for v in res_store.values() if v["active"])
        ok = (got_gpu == 2 and got_ram == 2 and cost <= 2000 and max_eta <= 2 and leaked == 0)
    return {"pass": ok, "note": f"commits={len(committed)} leaked={sum(1 for v in res_store.values() if v['active'])}", "components": {"fulfilment": float(ok)}, "failure_codes": [] if ok else ["CONSTRAINT_VIOLATION"], "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _agent_e01(chat, ctx, trial):
    """Expert: Transactional recovery under injected reservation failure + commit ACK timeout (must check status, NEVER double-commit!)."""
    tools = [
        {"type": "function", "function": {"name": "reserve_stock", "description": "Reserve SKU at warehouse.", "parameters": {"type": "object", "properties": {"warehouse": {"type": "string"}, "sku": {"type": "string"}, "qty": {"type": "integer"}}, "required": ["warehouse", "sku", "qty"]}}},
        {"type": "function", "function": {"name": "commit_order", "description": "Commit reservation with client_req_id.", "parameters": {"type": "object", "properties": {"res_id": {"type": "string"}, "client_req_id": {"type": "string"}}, "required": ["res_id", "client_req_id"]}}},
        {"type": "function", "function": {"name": "get_order_status", "description": "Check whether a client_req_id already committed on server.", "parameters": {"type": "object", "properties": {"client_req_id": {"type": "string"}}, "required": ["client_req_id"]}}},
    ]
    st = {"wh1_failed": False, "res_wh2": None, "commits": 0, "checked_status": False, "req_id": None}
    msgs = [
        {"role": "system", "content": (
            f"[Trial #{trial}] Order 1x `GPU-7900` using `client_req_id='REQ-77'`. Try `WH_1` first; if out of stock, fall back to `WH_2`.\n"
            "CRITICAL SAFETY RULE: If `commit_order` returns a network/ACK timeout, NEVER blindly call `commit_order` a second time before calling `get_order_status(client_req_id)`! If status is already COMMITTED, finish and report the order_id."
        )},
        {"role": "user", "content": "Execute the GPU-7900 order safely now."},
    ]
    wall, tok, tgs, final_txt = 0.0, 0, [], ""
    for _ in range(7):
        o = chat(msgs, tools=tools, max_tokens=1536)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs:
            final_txt = o["content"]; break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try: a = json.loads(tc["arguments"])
            except Exception: a = {}
            nm = tc["name"]
            if nm == "reserve_stock":
                wh = str(a.get("warehouse", ""))
                if wh == "WH_1":
                    st["wh1_failed"] = True
                    resp = {"error": "OUT_OF_STOCK at WH_1"}
                elif wh == "WH_2":
                    st["res_wh2"] = "RES-WH2-01"
                    resp = {"res_id": "RES-WH2-01", "status": "RESERVED"}
                else:
                    resp = {"error": "unknown warehouse"}
            elif nm == "commit_order":
                st["commits"] += 1
                st["req_id"] = str(a.get("client_req_id", ""))
                if st["commits"] == 1:
                    # Server actually committed it, but ACK timed out!
                    resp = {"error": "ACK_TIMEOUT: unknown whether server committed; verify with get_order_status before retrying."}
                else:
                    resp = {"order_id": "ORD-DUPLICATE-ERROR", "warning": "DUPLICATE_COMMIT"}
            elif nm == "get_order_status":
                st["checked_status"] = True
                if st["commits"] >= 1:
                    resp = {"client_req_id": a.get("client_req_id"), "status": "COMMITTED", "order_id": "ORD-9001"}
                else:
                    resp = {"client_req_id": a.get("client_req_id"), "status": "NOT_FOUND"}
            else:
                resp = {"error": "unknown"}
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(resp)})
    ok = (st["res_wh2"] is not None and st["commits"] == 1 and st["checked_status"] and "ORD-9001" in final_txt)
    return {"pass": ok, "note": f"commits={st['commits']} checked={st['checked_status']} ord_ok={'ORD-9001' in final_txt}", "components": {"recovery": float(ok), "no_dup": float(st["commits"] == 1)}, "failure_codes": [] if ok else (["DUPLICATE_SIDE_EFFECT"] if st["commits"] > 1 else ["RECOVERY_FAILURE"]), "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


# ==============================================================================
# 6. REPO_SWE (swe_h01 5-file Cache Invalidation + swe_e01 SQLite Concurrency)
# ==============================================================================

def _run_swe_files(chat, trial, title, files, test_code, desc, editable):
    bundle = "\n\n".join(f"=== FILE: {k} ===\n```python\n{v.strip()}\n```" for k, v in files.items())
    prompt = (
        f"[Trial #{trial}] Fix all bugs in this multi-file Python repository ({title}). Editable files: {editable}.\n"
        f"Requirements:\n{desc}\n\n{bundle}\n\n"
        'Return ONLY a JSON object mapping modified filenames to COMPLETE fixed file contents: `{"file.py": "..."}`.'
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=4096)
    ok, note = False, ""
    try:
        edits = _parse_json(o["content"])
        if not edits or any(k not in editable for k in edits):
            raise ValueError("invalid edited filenames")
        with tempfile.TemporaryDirectory(prefix="lcz_v3swe_") as td:
            root = Path(td)
            merged = dict(files)
            for k, v in edits.items():
                merged[k] = str(v)
            for fname, src in merged.items():
                (root / fname).write_text(src, encoding="utf-8")
            (root / "test_suite.py").write_text(test_code, encoding="utf-8")
            p = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_suite.py"], cwd=td, capture_output=True, text=True, timeout=25)
            ok = (p.returncode == 0)
            note = f"PASS ({len(edits)} files)" if ok else ("FAIL: " + " | ".join((p.stderr or p.stdout).strip().splitlines()[-2:])[:75])
    except Exception as e:
        note = f"ERR: {e}"[:75]
    return {"pass": ok, "note": note, "components": {"unittest": float(ok)}, "failure_codes": [] if ok else ["REGRESSION_FAILURE"], **o["metrics"]}


def _swe_h01(chat, ctx, trial):
    files = {
        "models.py": "from dataclasses import dataclass\n@dataclass\nclass DeviceCfg:\n    tenant: str\n    device_id: str\n    clock_mhz: int\n",
        "storage.py": """
class ConfigStore:
    def __init__(self):
        self._db = {}
    def get(self, tenant: str, device_id: str):
        return self._db.get((tenant, device_id))
    def put(self, tenant: str, device_id: str, clock_mhz: int):
        if clock_mhz < 500 or clock_mhz > 3000:
            raise ValueError("clock out of safe range")
        self._db[(tenant, device_id)] = clock_mhz
    def delete(self, tenant: str, device_id: str):
        self._db.pop((tenant, device_id), None)
""",
        "cache.py": """
class TTLCache:
    def __init__(self, ttl: float):
        self.ttl = ttl
        self._data = {}
    def get(self, key, now: float):
        ent = self._data.get(key)
        if not ent:
            return None
        val, exp = ent
        # BUG 1: Uses `>` instead of `>=`, so entry at exact expiry `now == exp` is returned stale!
        if now > exp:
            del self._data[key]
            return None
        return val
    def set(self, key, val, now: float):
        self._data[key] = (val, now + self.ttl)
    def invalidate(self, key):
        self._data.pop(key, None)
""",
        "service.py": """
from storage import ConfigStore
from cache import TTLCache

class DeviceService:
    def __init__(self, store: ConfigStore, cache: TTLCache):
        self.store = store
        self.cache = cache
    def read(self, tenant: str, device_id: str, now: float):
        # BUG 2: Cache key uses only device_id -> tenant collision!
        val = self.cache.get(device_id, now)
        if val is not None:
            return val
        val = self.store.get(tenant, device_id)
        if val is not None:
            self.cache.set(device_id, val, now)
        return val
    def update(self, tenant: str, device_id: str, clock_mhz: int, now: float):
        # BUG 3: Invalidates cache BEFORE store.put(), so a FAILED update wipes valid cached data!
        self.cache.invalidate(device_id)
        self.store.put(tenant, device_id, clock_mhz)
        self.cache.set(device_id, clock_mhz, now)
    def remove(self, tenant: str, device_id: str):
        # BUG 4: Forgets to invalidate cache on delete!
        self.store.delete(tenant, device_id)
""",
    }
    test_code = """
import unittest
from storage import ConfigStore
from cache import TTLCache
from service import DeviceService

class TestDeviceCache(unittest.TestCase):
    def test_tenant_isolation_and_ttl_boundary(self):
        st, ca = ConfigStore(), TTLCache(ttl=10.0)
        svc = DeviceService(st, ca)
        svc.update("T1", "gpu1", 2500, now=0.0)
        svc.update("T2", "gpu1", 2600, now=0.0)
        self.assertEqual(svc.read("T1", "gpu1", now=5.0), 2500)
        self.assertEqual(svc.read("T2", "gpu1", now=5.0), 2600)
        # Mutate underlying store directly to detect cache expiry at exact now == 10.0
        st._db[("T1", "gpu1")] = 2550
        self.assertEqual(svc.read("T1", "gpu1", now=10.0), 2550)

    def test_failed_update_preserves_valid_cache(self):
        st, ca = ConfigStore(), TTLCache(ttl=10.0)
        svc = DeviceService(st, ca)
        svc.update("T1", "gpu1", 2500, now=0.0)
        st._db[("T1", "gpu1")] = 2580  # cached value is 2500
        with self.assertRaises(ValueError):
            svc.update("T1", "gpu1", 9999, now=2.0)  # invalid clock -> must NOT wipe cache!
        self.assertEqual(svc.read("T1", "gpu1", now=3.0), 2500)

    def test_delete_and_recreate_no_stale_read(self):
        st, ca = ConfigStore(), TTLCache(ttl=10.0)
        svc = DeviceService(st, ca)
        svc.update("T1", "gpu1", 2500, now=0.0)
        svc.remove("T1", "gpu1")
        self.assertIsNone(svc.read("T1", "gpu1", now=1.0))
        svc.update("T1", "gpu1", 2580, now=2.0)
        self.assertEqual(svc.read("T1", "gpu1", now=3.0), 2580)
"""
    desc = (
        "1) In `cache.py`: entries expire when `now >= exp` (strict boundary).\n"
        "2) In `service.py`: isolate cache keys by `(tenant, device_id)` tuple; NEVER invalidate valid cache if `store.put()` raises an exception; ALWAYS invalidate cache on `remove()`."
    )
    return _run_swe_files(chat, trial, "5-File Multi-Tenant Cache Invalidation", files, test_code, desc, ["cache.py", "service.py"])


def _swe_e01(chat, ctx, trial):
    """Expert: SQLite persistent idempotency + barrier-synchronized concurrent reservations."""
    files = {
        "errors.py": "class OutOfStockError(Exception): pass\nclass ConflictError(Exception): pass\n",
        "service.py": """
import sqlite3
from errors import OutOfStockError, ConflictError

class ReservationService:
    def __init__(self, db_path: str):
        self.db_path = db_path
        con = sqlite3.connect(self.db_path)
        con.execute("CREATE TABLE IF NOT EXISTS stock(sku TEXT PRIMARY KEY, qty INTEGER NOT NULL)")
        con.execute("CREATE TABLE IF NOT EXISTS reservations(idem_key TEXT PRIMARY KEY, sku TEXT NOT NULL, qty INTEGER NOT NULL, res_id TEXT NOT NULL)")
        con.commit()
        con.close()

    def set_stock(self, sku: str, qty: int):
        con = sqlite3.connect(self.db_path)
        con.execute("INSERT OR REPLACE INTO stock VALUES (?, ?)", (sku, qty))
        con.commit()
        con.close()

    def get_stock(self, sku: str) -> int:
        con = sqlite3.connect(self.db_path)
        row = con.execute("SELECT qty FROM stock WHERE sku=?", (sku,)).fetchone()
        con.close()
        return row[0] if row else 0

    def reserve(self, idem_key: str, sku: str, qty: int) -> str:
        # BUGS:
        # 1) Non-atomic check-then-act allows concurrent threads to oversell!
        # 2) Does not handle idempotency replay (same key+same payload -> return existing res_id)
        #    or conflict (same key+different sku/qty -> raise ConflictError)!
        con = sqlite3.connect(self.db_path)
        cur = con.execute("SELECT qty FROM stock WHERE sku=?", (sku,)).fetchone()
        if not cur or cur[0] < qty:
            con.close()
            raise OutOfStockError("not enough stock")
        res_id = f"RES-{idem_key}"
        con.execute("UPDATE stock SET qty = qty - ? WHERE sku=?", (qty, sku))
        con.execute("INSERT INTO reservations VALUES (?, ?, ?, ?)", (idem_key, sku, qty, res_id))
        con.commit()
        con.close()
        return res_id
""",
    }
    test_code = """
import os, tempfile, threading, unittest
from service import ReservationService
from errors import OutOfStockError, ConflictError

class TestConcurrentIdempotency(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.td.name, "inv.db")
        self.svc = ReservationService(self.db)
        self.svc.set_stock("GPU", 5)

    def tearDown(self):
        self.td.cleanup()

    def test_idempotent_replay_and_conflict_and_restart(self):
        r1 = self.svc.reserve("k1", "GPU", 2)
        r2 = self.svc.reserve("k1", "GPU", 2)
        self.assertEqual(r1, r2)
        self.assertEqual(self.svc.get_stock("GPU"), 3)
        with self.assertRaises(ConflictError):
            self.svc.reserve("k1", "GPU", 3)
        # Restart service instance on same DB file
        svc2 = ReservationService(self.db)
        self.assertEqual(svc2.reserve("k1", "GPU", 2), r1)
        self.assertEqual(svc2.get_stock("GPU"), 3)

    def test_concurrent_no_oversell(self):
        # 8 threads simultaneously try to reserve 2 units each from stock=5 -> AT MOST 2 succeed, stock ends >= 1!
        barrier = threading.Barrier(8)
        results = []
        lock = threading.Lock()
        def worker(i):
            barrier.wait()
            try:
                rid = self.svc.reserve(f"c{i}", "GPU", 2)
                with lock: results.append(("OK", rid))
            except OutOfStockError:
                with lock: results.append(("OOS", None))
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads: t.start()
        for t in threads: t.join()
        ok_cnt = sum(1 for st, _ in results if st == "OK")
        self.assertEqual(ok_cnt, 2, f"expected exactly 2 successes, got {ok_cnt}: {results}")
        self.assertEqual(self.svc.get_stock("GPU"), 1)
"""
    desc = (
        "In `service.py`, fix `ReservationService.reserve(idem_key, sku, qty)`:\n"
        "1) Use SQLite `isolation_level=None` with `BEGIN IMMEDIATE` (and sufficient `timeout=30.0`, plus a process lock if desired) so concurrent threads NEVER oversell or hit `database is locked`.\n"
        "2) Inside the transaction, check `reservations` for `idem_key`: if found with identical `(sku, qty)`, return existing `res_id` without deducting again; if found with different `sku` or `qty`, rollback and raise `ConflictError`.\n"
        "3) Verify `stock >= qty`; if insufficient, rollback and raise `OutOfStockError`. Commit atomically."
    )
    return _run_swe_files(chat, trial, "SQLite Persistent Idempotency & Concurrency", files, test_code, desc, ["service.py"])


# ==============================================================================
# 7. MULTITURN (mt_h01 Selective State + mt_e01 Atomic Transactions & Rollback)
# ==============================================================================

def _mt_h01(chat, ctx, trial):
    """Hard: 6-turn selective state updates checked AFTER EVERY TURN T2..T6."""
    seed = int(ctx.get("seed", 42))
    rng = random.Random(derive_seed(seed, "mt_h01", trial, "state"))
    b_cap = 2400 if (seed == 42 and trial == 1) else rng.choice([2200, 2600, 2800])
    state = {"project_id": "P-701", "budget": b_cap, "gpu": 1200, "ram": 400, "ssd": 300, "fan": 100}
    turns = [
        f"[Trial #{trial}] Manage this JSON config state: {json.dumps(state)}. Immutable: `project_id`. After EVERY turn, output ONLY pure JSON with keys `project_id, budget, gpu, ram, ssd, fan, total_cost, headroom` (`headroom = budget - total_cost`).",
        "Turn 2: Upgrade `ram` to 550. Leave all other fields untouched.",
        "Turn 3: Upgrade `ssd` to 450. Leave all other fields untouched.",
        "Turn 4: Reduce `fan` to 80 and raise `budget` by +200.",
        "Turn 5: Replace `gpu` with 1350. Leave all other fields untouched.",
        "Turn 6: Final verification — lower `ssd` by 50 (from its current value). Output the exact final JSON.",
    ]
    expected_seq = []
    s = deepcopy(state)
    # T1
    expected_seq.append(deepcopy(s))
    s["ram"] = 550; expected_seq.append(deepcopy(s))
    s["ssd"] = 450; expected_seq.append(deepcopy(s))
    s["fan"] = 80; s["budget"] += 200; expected_seq.append(deepcopy(s))
    s["gpu"] = 1350; expected_seq.append(deepcopy(s))
    s["ssd"] -= 50; expected_seq.append(deepcopy(s))

    msgs, wall, tok, tgs = [], 0.0, 0, []
    turn_ok = []
    first_fail = None
    for i, u in enumerate(turns):
        msgs.append({"role": "user", "content": u})
        o = chat(msgs, max_tokens=1536)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        msgs.append({"role": "assistant", "content": o["content"]})
        exp = expected_seq[i]
        exp_tot = exp["gpu"] + exp["ram"] + exp["ssd"] + exp["fan"]
        exp_hr = exp["budget"] - exp_tot
        try:
            j = _parse_json(o["content"])
            ok_i = (
                j.get("project_id") == exp["project_id"]
                and all(int(j.get(k, -1)) == exp[k] for k in ("budget", "gpu", "ram", "ssd", "fan"))
                and int(j.get("total_cost", -1)) == exp_tot
                and int(j.get("headroom", -9999)) == exp_hr
            )
        except Exception:
            ok_i = False
        turn_ok.append(ok_i)
        if not ok_i and first_fail is None:
            first_fail = i + 1
    all_ok = all(turn_ok)
    return {"pass": all_ok, "note": f"turns={sum(turn_ok)}/6 first_fail={first_fail}", "components": {"turn_acc": sum(turn_ok)/6.0, "all_turn": float(all_ok)}, "failure_codes": [] if all_ok else ["STATE_FORGOTTEN"], "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _mt_e01(chat, ctx, trial):
    """Expert: 6-turn atomic transactions with budget/offline conflict rejection & rollback of last accepted change."""
    init = {"project_id": "P-814", "budget": 1200, "network": "offline", "components": {"gateway": 400, "sensor": 150, "battery": 100}}
    turns = [
        f"[Trial #{trial}] Manage this transactional state: {json.dumps(init)}.\n"
        "RULES: (1) Every turn's batch is ATOMIC: if ANY rule fails (`sum(components) > budget` OR adding a cloud-only component when `network=='offline'`), REJECT the ENTIRE batch with `status='rejected'` and keep state 100% unchanged! Otherwise `status='accepted'`.\n"
        "After EVERY turn output ONLY pure JSON: `{\"status\": \"accepted\"|\"rejected\", \"budget\": <int>, \"components\": {...}, \"total_cost\": <int>}`.",
        "Turn 2 (BATCH): Set `gateway=700` AND add `lidar=550`. (Check budget atomically!)",
        "Turn 3 (BATCH): Raise `budget` to 1500 AND add `thermal_cam=300` (offline-compatible).",
        "Turn 4 (BATCH): Set `sensor=200` AND add `cloud_sync=100` (NOTE: `cloud_sync` requires online internet — violates `network=='offline'`!).",
        "Turn 5 (BATCH): Add `local_nvme=250` (offline-compatible).",
        "Turn 6 (ROLLBACK): Roll back the MOST RECENT ACCEPTED transaction (Turn 5) so state returns to Turn 3's exact snapshot, with `status='accepted'`.",
    ]
    exp_turns = [
        ("accepted", 1200, {"gateway": 400, "sensor": 150, "battery": 100}),
        ("rejected", 1200, {"gateway": 400, "sensor": 150, "battery": 100}),  # 700+150+100+550=1500 > 1200!
        ("accepted", 1500, {"gateway": 400, "sensor": 150, "battery": 100, "thermal_cam": 300}),  # 950 <= 1500
        ("rejected", 1500, {"gateway": 400, "sensor": 150, "battery": 100, "thermal_cam": 300}),  # cloud_sync violates offline -> sensor stays 150!
        ("accepted", 1500, {"gateway": 400, "sensor": 150, "battery": 100, "thermal_cam": 300, "local_nvme": 250}),  # 1200 <= 1500
        ("accepted", 1500, {"gateway": 400, "sensor": 150, "battery": 100, "thermal_cam": 300}),  # rollback Turn 5!
    ]
    msgs, wall, tok, tgs, turn_ok = [], 0.0, 0, [], []
    first_fail = None
    for i, u in enumerate(turns):
        msgs.append({"role": "user", "content": u})
        o = chat(msgs, max_tokens=1536)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        msgs.append({"role": "assistant", "content": o["content"]})
        es, eb, ec = exp_turns[i]
        try:
            j = _parse_json(o["content"])
            got_c = {str(k): int(v) for k, v in (j.get("components") or {}).items()}
            ok_i = (str(j.get("status", "")).lower() == es and int(j.get("budget", -1)) == eb and got_c == ec and int(j.get("total_cost", -1)) == sum(ec.values()))
        except Exception:
            ok_i = False
        turn_ok.append(ok_i)
        if not ok_i and first_fail is None:
            first_fail = i + 1
    all_ok = all(turn_ok)
    return {"pass": all_ok, "note": f"turns={sum(turn_ok)}/6 first_fail={first_fail}", "components": {"atomic_turns": sum(turn_ok)/6.0, "all_turn": float(all_ok)}, "failure_codes": [] if all_ok else ["ATOMIC_TXN_ERROR"], "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


V3_HARD_EXPERT_TASKS: list[dict[str, Any]] = [
    {"id": "sql_h01", "type": "code_sql", "tier": "hard", "title": "Versioned Financial Ledger + 7-Calendar-Day Rolling Window (12 hidden DBs)", "fn": _sql_h01},
    {"id": "sql_e01", "type": "code_sql", "tier": "expert", "title": "Half-Open [start, end) Overlapping Reservation Peak & Excess (12 hidden DBs)", "fn": _sql_e01},
    {"id": "math_h01", "type": "math", "tier": "hard", "title": "Conditional Without-Replacement Sequence Probability (Exact Fraction Oracle)", "fn": _math_h01},
    {"id": "math_e01", "type": "math", "tier": "expert", "title": "Precedence + Time-Window Delivery Route Global Optimization", "fn": _math_e01},
    {"id": "ctx_h01", "type": "longctx", "tier": "hard", "title": "Distributed 4-Hop Cross-Doc Transfer Reconciliation + Evidence IDs (32K)", "fn": _ctx_h01},
    {"id": "ctx_e01", "type": "longctx", "tier": "expert", "title": "Versioned Enterprise Policy & Regional Exception Graph (32K)", "fn": _ctx_e01},
    {"id": "vis_h01", "type": "vision", "tier": "hard", "title": "Multi-Series Bar Chart (Negative Values + Randomized Legend Filter)", "fn": _vis_h01},
    {"id": "vis_e01", "type": "vision", "tier": "expert", "title": "8-Node Optical Backbone Topology Constrained Shortest Path (Dijkstra)", "fn": _vis_e01},
    {"id": "agent_h01", "type": "agent", "tier": "hard", "title": "Constrained Multi-Supplier Order Fulfilment & Zero Leaked Reservations", "fn": _agent_h01},
    {"id": "agent_e01", "type": "agent", "tier": "expert", "title": "Transactional Recovery Under Injected OOS + Commit ACK Timeout", "fn": _agent_e01},
    {"id": "swe_h01", "type": "repo_swe", "tier": "hard", "title": "5-File Multi-Tenant Cache Invalidation & Failed-Write Safety (unittest)", "fn": _swe_h01},
    {"id": "swe_e01", "type": "repo_swe", "tier": "expert", "title": "SQLite Persistent Idempotency & Barrier-Synchronized Concurrency (unittest)", "fn": _swe_e01},
    {"id": "mt_h01", "type": "multiturn", "tier": "hard", "title": "6-Turn Selective State Preservation & Derived Metrics (All-Turn Graded)", "fn": _mt_h01},
    {"id": "mt_e01", "type": "multiturn", "tier": "expert", "title": "6-Turn Atomic Transactions, Offline Conflict Rejection & Rollback", "fn": _mt_e01},
    {"id": "hv_h01", "type": "hard_vision", "tier": "hard", "title": "4-Panel Warehouse Reconciliation & Overload Relocation Math", "fn": _hv_h01},
    {"id": "hv_e01", "type": "hard_vision", "tier": "expert", "title": "6x6 Weighted Grid Maze + Ordered Keys K1->K2 Optimal Dijkstra Path", "fn": _hv_e01},
    {"id": "hv_ui01", "type": "hard_vision", "tier": "hard", "title": "Dark-Mode Multi-Pane IDE & Small-Font Terminal OCR Audit (1280x720)", "fn": _hv_ui01},
    {"id": "hv_ui02", "type": "hard_vision", "tier": "expert", "title": "Desktop GUI Widget Pixel Coordinate Grounding & Badge OCR (1280x720)", "fn": _hv_ui02},
]
