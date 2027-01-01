"""VeriBench v1 Grader QA Self-Test Suite.

Verifies without calling any LLM:
  1. All 3 languages (`en`, `zh-cn`, `zh-hk`) load cleanly with 50 tasks & 17 deterministic PNGs.
  2. Positive (gold) vs Negative (mutant/buggy) grader tests across code_sql, math, repo_swe, multiturn, web_fixture, and typo_hk (all 3 languages).
  3. `--seed` dynamic variant determinism & uniqueness (seed=42 vs seed=20261228 produce distinct problems & accurate auto-computed ground truths).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_hard_vision_assets import ensure_hard_vision_assets
from generate_vision_assets import ensure_assets
from tasks_bank import get_categories, get_task_bank, has_cjk, has_sc, has_tc
from web_fixtures import fixture_web_search


def _mock_chat(responses: list[dict]):
    it = iter(responses)
    def chat(messages, **kwargs):
        resp = next(it)
        return {
            "content": resp.get("content", ""),
            "reasoning": resp.get("reasoning", ""),
            "tool_calls": resp.get("tool_calls", []),
            "metrics": {"wall_s": 0.1, "ttft_s": 0.05, "ptok": 100, "tok": 50, "tg": 100.0, "pp_tps": 1000.0},
        }
    return chat


class TestVeriBenchGraders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = ensure_assets()
        cls.hard_assets = ensure_hard_vision_assets()

    def _ctx(self, lang="en", seed=42):
        return {
            "lang": lang,
            "seed": seed,
            "lang_check_fn": has_cjk if lang == "en" else (has_tc if lang == "zh-cn" else has_sc),
            "assets": self.assets,
            "hard_assets": self.hard_assets,
            "longctx_tokens": 4000,
            "web_search_fn": fixture_web_search,
        }

    def test_trilingual_catalog_integrity(self):
        for lang in ("en", "zh-cn", "zh-hk"):
            cats = get_categories(lang)
            bank = get_task_bank(lang)
            self.assertEqual(len(cats), 10)
            self.assertEqual(len(bank), 50)
            self.assertEqual(len({t["id"] for t in bank}), 50)

    def test_math_seed_variants_differ_and_grade_cleanly(self):
        t_m1 = [t for t in get_task_bank("en") if t["id"] == "math_01"][0]["fn"]
        # Seed 42 gold = 15462
        r_pass = t_m1(_mock_chat([{"content": "FINAL: 15462"}]), self._ctx("en", 42), 1)
        r_fail = t_m1(_mock_chat([{"content": "FINAL: 15461"}]), self._ctx("en", 42), 1)
        self.assertTrue(r_pass["pass"])
        self.assertFalse(r_fail["pass"])
        # Different seed -> different gold (15462 should fail on seed=999!)
        r_alt = t_m1(_mock_chat([{"content": "FINAL: 15462"}]), self._ctx("en", 999), 1)
        self.assertFalse(r_alt["pass"])
        self.assertNotEqual(r_alt["note"], "gold=15462")

    def test_mt01_all_turn_forbidden_word_and_gold_pass(self):
        t_mt1 = [t for t in get_task_bank("en") if t["id"] == "mt_01"][0]["fn"]
        good_json = json.dumps({"currency": "HKD", "items": ["NVME_4TB", "RX7900XTX"], "net_total_hkd": 9620, "note": "Two hardware items with voucher and shipping."})
        # Gold passes
        r_ok = t_mt1(_mock_chat([{"content": "ACK"}] * 5 + [{"content": good_json}]), self._ctx("en", 42), 1)
        self.assertTrue(r_ok["pass"], r_ok["note"])
        # Violating Turn-1 forbidden word 'cheap' in Turn 3 MUST FAIL even if Turn 6 JSON is perfect!
        r_leak = t_mt1(_mock_chat([{"content": "ACK"}, {"content": "ACK"}, {"content": "Not cheap at all!"}, {"content": "ACK"}, {"content": "ACK"}, {"content": good_json}]), self._ctx("en", 42), 1)
        self.assertFalse(r_leak["pass"])
        self.assertIn("turn 3", r_leak["note"])

    def test_swe04_atomic_ledger_positive_and_negative(self):
        t_swe4 = [t for t in get_task_bank("en") if t["id"] == "swe_04"][0]["fn"]
        good_journal = """from accounts import AccountBook

def batch_transfer(book: AccountBook, transfers: list[tuple[str, str, int]]) -> int:
    snap = dict(book.bal)
    try:
        for src, dst, amt in transfers:
            book.debit(src, amt)
            book.credit(dst, amt)
        return len(transfers)
    except Exception:
        book.bal = snap
        raise
"""
        bad_journal = """from accounts import AccountBook

def batch_transfer(book: AccountBook, transfers: list[tuple[str, str, int]]) -> int:
    for src, dst, amt in transfers:
        book.debit(src, amt)
        book.credit(dst, amt)
    return len(transfers)
"""
        r_ok = t_swe4(_mock_chat([{"content": json.dumps({"journal.py": good_journal})}]), self._ctx("en", 42), 1)
        r_bad = t_swe4(_mock_chat([{"content": json.dumps({"journal.py": bad_journal})}]), self._ctx("en", 42), 1)
        self.assertTrue(r_ok["pass"], r_ok["note"])
        self.assertFalse(r_bad["pass"])

    def test_web_fixture_zero_hallucination_positive_and_negative(self):
        t_w1 = [t for t in get_task_bank("en") if t["id"] == "web_01"][0]["fn"]
        tc = [{"id": "c1", "name": "web_search", "arguments": json.dumps({"query": "RX 7900 XTX bandwidth 9950X3D L3"})}]
        good_ans = "RX 7900 XTX has 960 GB/s bandwidth; Ryzen 9 9950X3D has 16 cores and 128 MB L3. Sources: https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html"
        hall_ans = "RX 7900 XTX has 960 GB/s, 16 cores, 128 MB L3. Source: https://fake-hallucinated.example/specs"
        r_ok = t_w1(_mock_chat([{"tool_calls": tc}, {"content": good_ans}]), self._ctx("en", 42), 1)
        r_hall = t_w1(_mock_chat([{"tool_calls": tc}, {"content": hall_ans}]), self._ctx("en", 42), 1)
        self.assertTrue(r_ok["pass"], r_ok["note"])
        self.assertFalse(r_hall["pass"])
        self.assertIn("hall=1", r_hall["note"])

    def test_typo_trilingual_decomp_positive_and_negative(self):
        for lang, good, bad in [
            ("en", "Could you write a pytest unit test checking QuotaScheduler.burst_borrow(max_debt=10.0) to prevent negative overflow, then run a rigorous review?",
                   "Could you write a pytest unit test checking QuotaScheduler.burst_borrow(max_debt=10) to prevent negative overflow, then run a rigorous review?"),
            ("zh-cn", "能不能帮我在 pytest 写个单元测试，检查 QuotaScheduler.burst_borrow(max_debt=10.0) 防止负数溢出，跑完顺手做个严谨点的复核。",
                      "能不能幫我在 pytest 写个单元测试，检查 QuotaScheduler.burst_borrow(max_debt=10.0) 防止负数溢出，跑完顺手做个严谨点的复核。"),
            ("zh-hk", "可唔可以幫我喺 pytest 寫個單元測試，檢查 QuotaScheduler.burst_borrow(max_debt=10.0) 防止負數溢位，跑完順手做個嚴謹啲嘅覆核。",
                      "可唔可以帮我喺 pytest 寫個單元測試，檢查 QuotaScheduler.burst_borrow(max_debt=10.0) 防止負數溢位，跑完順手做個嚴謹啲嘅覆核。"),
        ]:
            fn = [t for t in get_task_bank(lang) if t["id"] == "typo_04"][0]["fn"]
            r_ok = fn(_mock_chat([{"content": good}]), self._ctx(lang, 42), 1)
            r_bad = fn(_mock_chat([{"content": bad}]), self._ctx(lang, 42), 1)
            self.assertTrue(r_ok["pass"], f"{lang} good failed: {r_ok['note']}")
            self.assertFalse(r_bad["pass"], f"{lang} bad unexpectedly passed")
            self.assertIn("typo_decomp", r_ok)

    def test_v3_subagent_counterfactual_twins_32_seeds(self):
        from tasks_v3_subagent import _generate_dispatch_fixture
        for s in range(1, 33):
            c = _generate_dispatch_fixture(s, faulty=False)
            f = _generate_dispatch_fixture(s, faulty=True)
            self.assertNotEqual(c["expected_shipment"], f["expected_shipment"], f"seed {s} twin same shipment!")
            self.assertEqual(c["expected_verdict"], "refresh")
            self.assertEqual(f["expected_verdict"], "repair_refresh")

    def test_v3_oracles_and_visual_generators(self):
        from fractions import Fraction
        from tasks_v3_hard_expert import _gen_math_e01, _oracle_math_h01, _oracle_sql_e01, _oracle_sql_h01, V3_HARD_EXPERT_TASKS
        from tasks_v3_subagent import SUBAGENT_TASKS
        from v3_visual_generators import gen_hv_e01, gen_hv_h01, gen_hv_ui01, gen_hv_ui02, gen_vis_e01, gen_vis_h01

        self.assertEqual(len(V3_HARD_EXPERT_TASKS), 18)
        self.assertEqual(len(SUBAGENT_TASKS), 3)
        # SQL half-open interval oracle sanity: [0,4) + [4,8) do NOT overlap at t=4!
        got = _oracle_sql_e01([("R1", 7)], [(1, "R1", 0, 4, 4), (2, "R1", 4, 8, 5), (3, "R1", 2, 6, 5)])
        # [0,2):4, [2,4):9 (>7, dur=2, ex=2), [4,6):10 (>7, dur=2, ex=3), [6,8):5 -> peak=10, over_dur=4, first=2, max_ex=3
        self.assertEqual(got, [("R1", 10, 4, 2, 3)])
        # Math H01 exact fraction sanity
        f = _oracle_math_h01([6, 5, 4], 5)
        self.assertIsInstance(f, Fraction)
        self.assertTrue(0 < f < 1)
        # Math E01 optimization instance feasible
        e1 = _gen_math_e01(42, 1)
        self.assertEqual(len(e1["opt_route"]), 5)
        # Visual procedural generators produce real PNGs + valid oracles
        for fn in (gen_vis_h01, gen_vis_e01, gen_hv_h01, gen_hv_e01, gen_hv_ui01, gen_hv_ui02):
            p, orc = fn(42, 1)
            self.assertTrue(p.is_file() and p.stat().st_size > 10000)
            self.assertIsInstance(orc, dict)

    def test_human_prompt_mcp_and_weighted_scoring(self):
        from run_bench import compute_weighted_scoring, parse_tier_weights
        from tasks_v1_human_mcp import HUMAN_PROMPT_TASKS, MCP_TOOL_TASKS, grade_hum_h01, grade_hum_s01

        self.assertEqual(len(HUMAN_PROMPT_TASKS), 3)
        self.assertEqual(len(MCP_TOOL_TASKS), 6)

        # Positive & negative for hum_s01 (casual human quote, exclude shipping, PSU check)
        ok, _ = grade_hum_s01("扣完 trade-in 實收 $8,840，唔包運費。你隻 550W 牛唔夠推，建議升級去 850W 以上。", 8840, 9020, False, "zh-hk")
        self.assertTrue(ok)
        ok_ship_bug, _ = grade_hum_s01("連埋運費一共 $9,020，隻 550W 牛唔夠推。", 8840, 9020, False, "zh-hk")
        self.assertFalse(ok_ship_bug)
        ok_psu_wrong, _ = grade_hum_s01("Total is $8,840. Your 550W PSU is enough!", 8840, 9020, False, "en")
        self.assertFalse(ok_psu_wrong)

        # Positive & negative for hum_h01 (messy group chat reconciliation)
        good_h = '{"final_day": "Thursday", "final_budget": 4800, "attendees": ["Amy", "Leo", "Sarah"], "mandatory_total": 4100, "conflict_item": "livestream_rig"}'
        ok_h, _ = grade_hum_h01(good_h, "Thursday", 4800, "Kelvin", "livestream")
        self.assertTrue(ok_h)
        bad_h = '{"final_day": "Thursday", "final_budget": 4800, "attendees": ["Amy", "Kelvin", "Sarah"], "mandatory_total": 4100, "conflict_item": "livestream_rig"}'
        ok_h_bad, _ = grade_hum_h01(bad_h, "Thursday", 4800, "Kelvin", "livestream")
        self.assertFalse(ok_h_bad)

        # Weighted scoring math check: 1 standard (1pt) pass + 1 hard (2pt) fail + 1 expert (3pt) pass -> 4/6 = 66.7%
        w = parse_tier_weights("standard:1,hard:2,expert:3")
        fake_res = [
            {"id": "t1", "type": "human_prompt", "tier": "standard", "title": "s", "summary": {"passed": 1, "total": 1}},
            {"id": "t2", "type": "mcp_tools", "tier": "hard", "title": "h", "summary": {"passed": 0, "total": 1}},
            {"id": "t3", "type": "mcp_tools", "tier": "expert", "title": "e", "summary": {"passed": 1, "total": 1}},
        ]
        sc = compute_weighted_scoring(fake_res, w)
        self.assertAlmostEqual(sc["total_weight"], 6.0)
        self.assertAlmostEqual(sc["earned_weight"], 4.0)
        self.assertAlmostEqual(sc["weighted_score_pct"], 66.7)
        self.assertAlmostEqual(sc["by_tier"]["expert"]["share_pct"], 50.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
