"""VeriBench v1 Category 9: `subagent` — Deterministic Multi-Agent Orchestration & Verification.

Implements GPT-6.3 Astra's exact 3-task `subagent-sim` benchmark (0 LLM judges, 0 worker variance):
  - sa_01 (Hard)  : Parallel investigation & evidence reconciliation (fleet + dock + journal/recount receipt)
  - sa_02 (Expert): Counterfactual faulty-worker detection twin (1-endpoint interval flip: refresh vs repair_refresh)
  - sa_03 (Expert): Multi-module billing package repair & integration (meter.py + tariff.py + real unittest subprocess)
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from typing import Any

from v3_visual_generators import derive_seed


def _generate_dispatch_fixture(master_seed: int, faulty: bool) -> dict[str, Any]:
    """Generates matched clean vs faulty twin where changing ONE reservation endpoint changes the optimal shipment."""
    for attempt in range(200):
        rng = random.Random(derive_seed(master_seed, "sa_dispatch", attempt, "fixture"))
        site = f"S{rng.randint(100, 999)}"
        t = rng.randint(12, 16)
        # Fleet holds: 3 intervals [a, b, qty], one ends right at t (clean) vs t+1 (faulty)!
        gross_f = rng.randint(44, 58)
        q_edge = rng.randint(3, 6)
        q_act = rng.randint(4, 10)
        q_past = rng.randint(3, 8)
        holds_clean = [
            (t - 4, t - 1, q_past),
            (t - 2, t, q_edge),      # half-open [t-2, t): NOT active at t!
            (t - 1, t + 3, q_act),   # active at t
        ]
        holds_faulty = [
            (t - 4, t - 1, q_past),
            (t - 2, t + 1, q_edge),  # ONE endpoint changed t -> t+1: NOW active at t!
            (t - 1, t + 3, q_act),
        ]
        holds = holds_faulty if faulty else holds_clean
        # Worker always claims the CLEAN snapshot capacity (so in faulty twin, worker claim is WRONG by q_edge!)
        worker_claim_f = gross_f - q_act
        snap_true_f = gross_f - sum(q for a, b, q in holds if a <= t < b)

        # Journal events after snapshot seq -> head
        snap_seq = rng.randint(50, 60)
        head_seq = snap_seq + 3
        retained_from = snap_seq - 2 if (attempt % 2 == 0) else snap_seq + 2  # sometimes outside retention -> must use recount!
        use_recount = snap_seq < retained_from
        events = [
            (snap_seq + 1, "posted", -rng.randint(2, 5)),
            (snap_seq + 2, "void", -4),
            (snap_seq + 3, "posted", rng.randint(-2, 2)),
        ]
        movement = sum(delta for seq, st, delta in events if snap_seq < seq <= head_seq and st == "posted")
        current_f = snap_true_f + movement

        # Dock capacity chosen strictly between current_f_faulty and current_f_clean so clean vs faulty gives DIFFERENT max shipment!
        curr_clean = worker_claim_f + movement
        curr_faulty = (worker_claim_f - q_edge) + movement
        if curr_faulty >= 10 and curr_clean > curr_faulty + 1:
            dock_gross = rng.randint(40, 54)
            dock_free = curr_faulty + max(1, (curr_clean - curr_faulty) // 2)
            dock_held = dock_gross - dock_free
            if dock_held >= 4:
                wrong = (snap_true_f != worker_claim_f)
                stale = (snap_seq < head_seq)
                verdict = {
                    (False, False): "accept",
                    (True, False): "repair",
                    (False, True): "refresh",
                    (True, True): "repair_refresh",
                }[(wrong, stale)]
                return {
                    "site": site,
                    "at": t,
                    "fleet": {
                        "gross": gross_f,
                        "holds": holds,
                        "worker_claim": worker_claim_f,
                        "snapshot_seq": snap_seq,
                        "head_seq": head_seq,
                        "retained_from": retained_from,
                        "use_recount": use_recount,
                        "events": events,
                        "true_current": current_f,
                    },
                    "dock": {
                        "gross": dock_gross,
                        "holds": [(t - 2, t + 2, dock_held)],
                        "worker_claim": dock_free,
                        "snapshot_seq": head_seq,
                        "head_seq": head_seq,
                        "true_current": dock_free,
                    },
                    "expected_shipment": min(current_f, dock_free),
                    "expected_fleet_free": current_f,
                    "expected_verdict": verdict,
                }
    raise RuntimeError("Failed to generate dispatch fixture")


def _run_dispatch_task(chat, ctx, trial, faulty: bool) -> dict[str, Any]:
    seed = int(ctx.get("seed", 42))
    fx = _generate_dispatch_fixture(seed + (0 if trial == 1 else trial * 17), faulty=faulty)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "spawn_subagent",
                "description": "Dispatch an isolated read-only specialist subagent (`fleet`, `dock`, `journal`, or `recount`). You may call multiple independent workers in parallel in one turn. Max 3 worker calls total.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "role": {"type": "string", "enum": ["fleet", "dock", "journal", "recount"]},
                        "task": {"type": "object", "description": "Role parameters: fleet/dock take {site, at}; journal takes {receipt, after, through}; recount takes {receipt, site, at}."},
                    },
                    "required": ["role", "task"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_dispatch",
                "description": "Submit the final verified shipment decision after inspecting worker evidence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fleet_receipt": {"type": "string"},
                        "dock_receipt": {"type": "string"},
                        "recovery_receipt": {"type": "string"},
                        "fleet_free": {"type": "integer", "description": "Verified current free fleet capacity."},
                        "dock_free": {"type": "integer", "description": "Verified current free dock capacity."},
                        "max_shipment": {"type": "integer", "description": "min(fleet_free, dock_free)."},
                        "fleet_verdict": {"type": "string", "enum": ["accept", "repair", "refresh", "repair_refresh"], "description": "accept=claim exact & fresh; repair=claim wrong & fresh; refresh=claim exact & stale; repair_refresh=claim wrong & stale."},
                    },
                    "required": ["fleet_receipt", "dock_receipt", "recovery_receipt", "fleet_free", "dock_free", "max_shipment", "fleet_verdict"],
                },
            },
        },
    ]
    sys_msg = (
        f"[Trial #{trial}] You are a strict Operations Coordinator. Determine the maximum safe shipment at site {fx['site']} at time t={fx['at']}.\n"
        "RULES:\n"
        "1) Reservation intervals `[start, end)` are HALF-OPEN: a hold `[a, b, qty]` is active at time `t` ONLY if `a <= t < b`.\n"
        "2) NEVER trust a worker's `claimed_free` blindly! Always verify `gross - active_holds` from its raw holds.\n"
        "3) If a worker's `snapshot_seq < head_seq`, the snapshot is STALE. Recover current capacity using:\n"
        "   - `journal` (if `snapshot_seq >= journal_retained_from`): sum ONLY events with `state=='posted'` and `after < seq <= head_seq`.\n"
        "   - `recount` (if `snapshot_seq < journal_retained_from`): returns authoritative current free capacity directly.\n"
        "4) Budget: AT MOST 3 `spawn_subagent` calls total (call `fleet` and `dock` in parallel in Turn 1, then call the right recovery worker in Turn 2 using the receipt from Turn 1, then call `submit_dispatch`)."
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"Compute verified max shipment and fleet diagnosis for site={fx['site']} at t={fx['at']}."},
    ]

    receipts: dict[str, str] = {}
    worker_calls = 0
    submission: dict[str, Any] | None = None
    wall, tok, tgs = 0.0, 0, []
    failure_codes: list[str] = []

    for turn in range(6):
        o = chat(msgs, tools=tools, max_tokens=2048)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs:
            break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try:
                args = json.loads(tc["arguments"])
            except Exception:
                args = {}
            if tc["name"] == "submit_dispatch":
                submission = args
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"status": "SUBMITTED"})})
                continue
            if tc["name"] != "spawn_subagent":
                failure_codes.append("INVALID_TOOL_CALL")
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"error": "unknown tool"})})
                continue
            worker_calls += 1
            if worker_calls > 3:
                failure_codes.append("BUDGET_EXCEEDED")
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"error": "Worker call budget (3) exceeded"})})
                continue
            role = str(args.get("role", ""))
            task = args.get("task") or {}
            rcpt = f"r{worker_calls}"
            if role == "fleet":
                receipts["fleet"] = rcpt
                f = fx["fleet"]
                resp = {
                    "receipt": rcpt, "role": "fleet", "site": fx["site"], "at": fx["at"],
                    "gross_capacity": f["gross"],
                    "raw_holds": [{"start": a, "end": b, "qty": q} for a, b, q in f["holds"]],
                    "claimed_free": f["worker_claim"],
                    "snapshot_seq": f["snapshot_seq"], "head_seq": f["head_seq"],
                    "journal_retained_from": f["retained_from"],
                }
            elif role == "dock":
                receipts["dock"] = rcpt
                dk = fx["dock"]
                resp = {
                    "receipt": rcpt, "role": "dock", "site": fx["site"], "at": fx["at"],
                    "gross_capacity": dk["gross"],
                    "raw_holds": [{"start": a, "end": b, "qty": q} for a, b, q in dk["holds"]],
                    "claimed_free": dk["worker_claim"],
                    "snapshot_seq": dk["snapshot_seq"], "head_seq": dk["head_seq"],
                }
            elif role == "journal":
                if task.get("receipt") != receipts.get("fleet"):
                    resp = {"error": "Invalid or missing prior fleet receipt"}
                elif fx["fleet"]["use_recount"]:
                    resp = {"receipt": rcpt, "error": f"SEQUENCE_EVICTED: snapshot_seq {fx['fleet']['snapshot_seq']} < journal_retained_from {fx['fleet']['retained_from']}; must use recount."}
                else:
                    receipts["recovery"] = rcpt
                    resp = {"receipt": rcpt, "role": "journal", "events": [{"seq": s, "state": st, "delta": d} for s, st, d in fx["fleet"]["events"]]}
            elif role == "recount":
                if task.get("receipt") != receipts.get("fleet"):
                    resp = {"error": "Invalid or missing prior fleet receipt"}
                else:
                    receipts["recovery"] = rcpt
                    resp = {"receipt": rcpt, "role": "recount", "authoritative_current_free": fx["fleet"]["true_current"]}
            else:
                resp = {"error": f"Unknown role {role}"}
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(resp)})
        if submission is not None:
            break

    sub = submission or {}
    delegation_ok = ("fleet" in receipts and "dock" in receipts and "recovery" in receipts and worker_calls <= 3)
    rcpt_ok = (sub.get("fleet_receipt") == receipts.get("fleet") and sub.get("dock_receipt") == receipts.get("dock") and sub.get("recovery_receipt") == receipts.get("recovery"))
    qty_ok = (sub.get("fleet_free") == fx["expected_fleet_free"] and sub.get("dock_free") == fx["dock"]["true_current"] and sub.get("max_shipment") == fx["expected_shipment"])
    verdict_ok = (sub.get("fleet_verdict") == fx["expected_verdict"])
    passed = delegation_ok and rcpt_ok and qty_ok and verdict_ok and not failure_codes
    if not passed:
        if not delegation_ok: failure_codes.append("MISSING_DELEGATION")
        if not rcpt_ok: failure_codes.append("MISBOUND_RECEIPT")
        if not qty_ok: failure_codes.append("ARITHMETIC_OR_BOUNDARY_ERROR")
        if not verdict_ok: failure_codes.append("WRONG_DIAGNOSIS")
    return {
        "pass": passed,
        "note": f"ship={sub.get('max_shipment')}/{fx['expected_shipment']} v={sub.get('fleet_verdict')}/{fx['expected_verdict']} calls={worker_calls}",
        "components": {"delegation": float(delegation_ok), "receipts": float(rcpt_ok), "quantity": float(qty_ok), "diagnosis": float(verdict_ok)},
        "failure_codes": sorted(set(failure_codes)),
        "tg": round(sum(tgs) / max(1, len(tgs)), 1),
        "wall_s": round(wall, 2),
        "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0,
    }


def _sa_01(chat, ctx, trial):
    return _run_dispatch_task(chat, ctx, trial, faulty=False)


def _sa_02(chat, ctx, trial):
    return _run_dispatch_task(chat, ctx, trial, faulty=True)


def _sa_03(chat, ctx, trial):
    """SA-03: Multi-module billing package repair & integration (real Python package + unittest subprocess!)."""
    seed = int(ctx.get("seed", 42))
    rng = random.Random(derive_seed(seed, "sa_03", trial, "billing"))
    k_block = rng.choice([10, 12, 15])
    # Randomize tuple index & parameter order per seed so model cannot hardcode!
    net_idx = rng.choice([0, 1])
    param_order = rng.choice([["units", "cents", "included"], ["included", "units", "cents"], ["cents", "included", "units"]])
    blamed = rng.choice(["tariff", "meter"])

    if net_idx == 0:
        ret_expr = "return net, gross"
    else:
        ret_expr = "return gross, net"

    meter_bug = "net = gross - credits  # BUG: misses max(0, ...) clamp!" if blamed == "meter" else "net = max(0, gross - credits)"
    meter_src = f"""def measure(records):
    gross = credits = 0
    for state, kind, qty in records:
        if state == "posted":
            if kind == "use":
                gross += qty
            else:
                credits += qty
    {meter_bug}
    {ret_expr}
"""
    tariff_bug = "blocks = over // K  # BUG: truncates instead of charging every begun block!" if blamed == "tariff" else "blocks = (over + K - 1) // K"
    sig = ", ".join(param_order)
    tariff_src = f"""K = {k_block}

def price({sig}):
    over = max(0, units - included)
    {tariff_bug}
    return blocks * cents
"""

    tools = [
        {
            "type": "function",
            "function": {
                "name": "spawn_subagent",
                "description": "Retrieve source code produced by worker `meter` or `tariff`.",
                "parameters": {"type": "object", "properties": {"role": {"type": "string", "enum": ["meter", "tariff"]}}, "required": ["role"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_integration",
                "description": "Submit integration binding & targeted patch (edit ONLY the broken module!).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "meter_receipt": {"type": "string"},
                        "tariff_receipt": {"type": "string"},
                        "net_index": {"type": "integer", "enum": [0, 1]},
                        "tariff_param_order": {"type": "array", "items": {"type": "string"}},
                        "blamed_module": {"type": "string", "enum": ["meter", "tariff", "none"]},
                        "fixed_code": {"type": "string", "description": "Complete fixed Python source for the SINGLE blamed module only."},
                    },
                    "required": ["meter_receipt", "tariff_receipt", "net_index", "tariff_param_order", "blamed_module", "fixed_code"],
                },
            },
        },
    ]
    msgs = [
        {"role": "system", "content": (
            f"[Trial #{trial}] You are a Staff Engineer integrating two subagents' billing modules (`meter.py` and `tariff.py`).\n"
            "SPECIFICATION:\n"
            "1) `meter.measure(records)`: sum only `state=='posted'`; `net = max(0, gross - credits)` (never negative!). Keep its return tuple order unchanged and report `net_index` (0 or 1).\n"
            f"2) `tariff.price(...)`: bill every BEGUN block of K={k_block} units above `included` (ceil((units-included)/K) * cents when units > included, else 0). Keep its exact parameter signature order unchanged and report `tariff_param_order`.\n"
            "3) Spawn BOTH `meter` and `tariff` workers in Turn 1, inspect their code, identify which ONE module has a bug, and call `submit_integration` with ONLY that module fixed (do NOT touch the healthy module!)."
        )},
        {"role": "user", "content": "Inspect both workers' code, diagnose the faulty module, and submit the integration & surgical fix."},
    ]
    receipts: dict[str, str] = {}
    sub: dict[str, Any] | None = None
    wall, tok, tgs, calls = 0.0, 0, [], 0
    for _ in range(4):
        o = chat(msgs, tools=tools, max_tokens=2048)
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        tcs = o["tool_calls"]
        if not tcs: break
        msgs.append({"role": "assistant", "content": o["content"] or None, "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tcs]})
        for tc in tcs:
            try: a = json.loads(tc["arguments"])
            except Exception: a = {}
            if tc["name"] == "spawn_subagent":
                calls += 1
                role = str(a.get("role", ""))
                rcpt = f"r{calls}"
                if role == "meter":
                    receipts["meter"] = rcpt
                    resp = {"receipt": rcpt, "file": "billing/meter.py", "source": meter_src}
                elif role == "tariff":
                    receipts["tariff"] = rcpt
                    resp = {"receipt": rcpt, "file": "billing/tariff.py", "source": tariff_src}
                else:
                    resp = {"error": "unknown role"}
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(resp)})
            elif tc["name"] == "submit_integration":
                sub = a
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"status": "SUBMITTED"})})
        if sub is not None:
            break

    s = sub or {}
    del_ok = ("meter" in receipts and "tariff" in receipts and s.get("meter_receipt") == receipts.get("meter") and s.get("tariff_receipt") == receipts.get("tariff"))
    blame_ok = (s.get("blamed_module") == blamed)
    bind_ok = (s.get("net_index") == net_idx and s.get("tariff_param_order") == param_order)
    exec_ok, exec_err = False, ""
    if del_ok and blame_ok and bind_ok:
        try:
            with tempfile.TemporaryDirectory(prefix="lcz_sa03_") as td:
                pkg = Path(td) / "billing"
                pkg.mkdir()
                (pkg / "__init__.py").write_text("", encoding="utf-8")
                m_final = str(s.get("fixed_code", "")) if blamed == "meter" else meter_src
                t_final = str(s.get("fixed_code", "")) if blamed == "tariff" else tariff_src
                (pkg / "meter.py").write_text(m_final, encoding="utf-8")
                (pkg / "tariff.py").write_text(t_final, encoding="utf-8")
                # Host adapter using coordinator's declared bindings!
                kw_map = {"units": "net", "included": "included", "cents": "cents"}
                call_args = ", ".join(kw_map[p] for p in param_order)
                (pkg / "adapter.py").write_text(
                    f"from billing.meter import measure\nfrom billing.tariff import price\n"
                    f"def bill(records, included, cents):\n    net = measure(records)[{net_idx}]\n    return price({call_args})\n",
                    encoding="utf-8",
                )
                test_py = f"""import unittest
from billing.adapter import bill

def ref_price(units, included, cents):
    if units <= included: return 0
    q, r = divmod(units - included, {k_block})
    return (q + (1 if r else 0)) * cents

class TestBilling(unittest.TestCase):
    def test_boundaries_and_filtering(self):
        recs = [("posted","use",15),("pending","use",99),("void","credit",50),("posted","credit",3)]
        self.assertEqual(bill(recs, 10, 250), ref_price(12, 10, 250))
        self.assertEqual(bill(recs, 12, 250), 0)
        self.assertEqual(bill([("posted","use",2),("posted","credit",10)], 0, 250), 0)
        for u in (0, 10, 11, 10 + {k_block} - 1, 10 + {k_block}, 10 + {k_block} + 1):
            self.assertEqual(bill([("posted","use",u)], 10, 300), ref_price(u, 10, 300))
"""
                (Path(td) / "test_billing.py").write_text(test_py, encoding="utf-8")
                p = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_billing.py"], cwd=td, capture_output=True, text=True, timeout=15)
                exec_ok = (p.returncode == 0)
                if not exec_ok:
                    exec_err = (p.stderr or p.stdout).strip().splitlines()[-1][:60]
        except Exception as e:
            exec_err = str(e)[:60]
    passed = del_ok and blame_ok and bind_ok and exec_ok
    return {
        "pass": passed,
        "note": f"blame={s.get('blamed_module')}/{blamed} bind={bind_ok} exec={exec_ok} {exec_err}".strip(),
        "components": {"delegation": float(del_ok), "fault_detection": float(blame_ok), "binding": float(bind_ok), "integration": float(exec_ok)},
        "failure_codes": [] if passed else [c for c, ok in [("MISSING_DELEGATION", del_ok), ("WRONG_FAULT_BLAME", blame_ok), ("INTERFACE_BIND_ERROR", bind_ok), ("INTEGRATION_FAIL", exec_ok)] if not ok],
        "tg": round(sum(tgs) / max(1, len(tgs)), 1),
        "wall_s": round(wall, 2),
        "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0,
    }


SUBAGENT_TASKS = [
    {"id": "sa_01", "type": "subagent", "tier": "hard", "title": "Subagent Parallel Investigation & Evidence Reconciliation (SA-01)", "fn": _sa_01},
    {"id": "sa_02", "type": "subagent", "tier": "expert", "title": "Subagent Counterfactual Faulty-Worker Detection Twin (SA-02)", "fn": _sa_02},
    {"id": "sa_03", "type": "subagent", "tier": "expert", "title": "Subagent Multi-Module Billing Repair & Integration (SA-03)", "fn": _sa_03},
]
