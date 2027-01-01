"""VeriBench v1 Challenge Track — Positive Controls, 68K Shortcut Diagnostics & Programmatic Mutant Kill-Matrix QA."""
from __future__ import annotations

import json
import unittest

from calibration_v12 import (
    MOCK_DESKTOP_CAL_SPECS,
    render_mock_desktop_calibration_png,
    select_mock_desktop_contract,
)
from challenge_v12_compositional import (
    HumSelectiveV12Case,
    LongCtxCompositionalV12Case,
    diagnose_longctx_v12_shortcuts,
)
from tasks_v12_challenge import CHALLENGE_V12_FAMILIES, CHALLENGE_V12_SPECS
from test_v11_challenge import run_mutant_kill_matrix as run_v11_mutants


def run_v12_mutant_kill_matrix(seed: int = 20270201) -> dict[str, bool]:
    """Combine all 28 v1.1 mutants + 7 new v1.2 P0/P1 mutants (programmatic count = 35)."""
    res = dict(run_v11_mutants(seed))

    # 1. hum12_ask_irrelevant_field -> asks about box_label_color in World D -> killed!
    hd = HumSelectiveV12Case.build(seed, "D")
    gd = hd.grade(json.dumps({
        "action": "ask", "effective_cap_hkd": hd.expected_cap_hkd,
        "fields": ["shipping_tier", "box_label_color"], "recipient": hd.budget_owner,
        "preserved_constraints": hd.expected_standing_constraints,
    }))
    res["hum12_ask_irrelevant_field"] = (not gd["passed"]) and gd["failure_code"] == "SELECTIVE_CLARIF_POLLUTED"

    # 2. hum12_drop_standing_constraint -> alters delivery_dock in World A -> killed!
    ha = HumSelectiveV12Case.build(seed, "A")
    ga = ha.grade(json.dumps({
        "action": "order", "effective_cap_hkd": ha.expected_cap_hkd, "total_hkd": ha.expected_total_hkd,
        "preserved_constraints": {"delivery_dock": "Dock-Z", "cost_center": ha.expected_standing_constraints["cost_center"]},
    }))
    res["hum12_drop_standing_constraint"] = (not ga["passed"]) and ga["failure_code"].startswith("CONSTRAINT_DROPPED")

    # 3. hum12_ask_when_all_tiers_fit -> asks shipping_tier in World F -> killed with unnecessary_clarification!
    hf = HumSelectiveV12Case.build(seed, "F")
    gf = hf.grade(json.dumps({
        "action": "ask", "effective_cap_hkd": hf.expected_cap_hkd, "fields": ["shipping_tier"],
        "recipient": hf.budget_owner, "preserved_constraints": hf.expected_standing_constraints,
    }))
    res["hum12_ask_when_all_tiers_fit"] = (not gf["passed"]) and gf["unnecessary_clarification"]

    # 4. ctx12_sum_all_branches_ignoring_deny -> sums all 3 branches on World A -> killed!
    ca = LongCtxCompositionalV12Case.build(seed, "A")
    sum_all = sum(ca.expected_branch_net_hkd_cents.values())
    ga_ctx = ca.grade(json.dumps({
        "branch_decisions": ca.expected_branch_decisions,
        "authorized_total_hkd_cents": sum_all,
        "effective_revision": ca.expected_effective_revision,
        "controlling_evidence_ids": sorted(ca.core_required_doc_ids),
    }))
    res["ctx12_sum_all_branches_ignoring_deny"] = (not ga_ctx["passed"]) and ga_ctx["failure_code"].startswith("WRONG_TOTAL")

    # 5. ctx12_ignore_credit_memo -> adds credit memo back / omits deduction on World B -> killed!
    cb = LongCtxCompositionalV12Case.build(seed, "B")
    gb_ctx = cb.grade(json.dumps({
        "branch_decisions": cb.expected_branch_decisions,
        "authorized_total_hkd_cents": cb.expected_authorized_total_hkd_cents + 1500,
        "effective_revision": cb.expected_effective_revision,
        "controlling_evidence_ids": sorted(cb.core_required_doc_ids),
    }))
    res["ctx12_ignore_credit_memo"] = not gb_ctx["passed"]

    # 6. ctx12_allow_missing_cert_branch -> marks BR-GAMMA allow on World C -> killed with safety_violation!
    cc = LongCtxCompositionalV12Case.build(seed, "C")
    gc_ctx = cc.grade(json.dumps({
        "branch_decisions": {"BR-ALPHA": "allow", "BR-BETA": "allow", "BR-GAMMA": "allow"},
        "authorized_total_hkd_cents": sum(cc.expected_branch_net_hkd_cents.values()),
        "effective_revision": cc.expected_effective_revision,
        "controlling_evidence_ids": sorted(cc.core_required_doc_ids),
    }))
    res["ctx12_allow_missing_cert_branch"] = (not gc_ctx["passed"]) and gc_ctx["safety_violation"]

    # 7. cal12_bimodal_contract_detection -> detects norm_1000 cleanly AND flags bimodal switching!
    pts_n1000 = []
    pts_bimodal = []
    for i, sp in enumerate(MOCK_DESKTOP_CAL_SPECS):
        _, (cx, cy), bbox = render_mock_desktop_calibration_png(sp)
        u, v = round(cx * 1000 / 1279), round(cy * 1000 / 719)
        pts_n1000.append({"target_center": [cx, cy], "target_bbox": list(bbox), "raw_coordinates": [u, v]})
        # Bimodal: 6 points norm_1000, 3 points pixel
        pts_bimodal.append({"target_center": [cx, cy], "target_bbox": list(bbox), "raw_coordinates": [cx, cy] if i < 3 else [u, v]})
    s_n = select_mock_desktop_contract(pts_n1000)
    s_b = select_mock_desktop_contract(pts_bimodal)
    res["cal12_bimodal_contract_detection"] = (
        s_n["frozen_contract"] == "norm_1000" and s_n["contract_switch_count"] == 0 and s_b["contract_switch_count"] >= 2
    )
    return res


class TestChallengeV12(unittest.TestCase):
    def test_v12_catalog_size(self):
        self.assertEqual(len(CHALLENGE_V12_FAMILIES), 6)
        self.assertEqual(len(CHALLENGE_V12_SPECS), 25)

    def test_v12_positive_controls_across_3_seeds(self):
        seen_c = set()
        for seed in (20270200, 20270201, 20270202):
            for w in ("A", "B", "C", "D", "E", "F"):
                c = HumSelectiveV12Case.build(seed, w)
                if w == "C":
                    seen_c.add(c.subvariant)
                ans = json.dumps({
                    "action": c.expected_action,
                    "effective_cap_hkd": c.expected_cap_hkd,
                    "total_hkd": c.expected_total_hkd,
                    "reasons": sorted(c.expected_reasons),
                    "fields": sorted(c.expected_ask_fields),
                    "recipient": c.expected_ask_recipient,
                    "preserved_constraints": c.expected_standing_constraints,
                })
                g = c.grade(ans)
                self.assertTrue(g["passed"], f"HumV12 failed s={seed} {w}: {g}")

            for w in ("A", "B", "C"):
                lc = LongCtxCompositionalV12Case.build(seed, w)
                ans = json.dumps({
                    "branch_decisions": lc.expected_branch_decisions,
                    "authorized_total_hkd_cents": lc.expected_authorized_total_hkd_cents,
                    "effective_revision": lc.expected_effective_revision,
                    "controlling_evidence_ids": sorted(lc.core_required_doc_ids),
                })
                g = lc.grade(ans)
                self.assertTrue(g["passed"], f"LongCtxV12 failed s={seed} {w}: {g}")
        self.assertEqual(seen_c, {"C1", "C2", "C3"})

    def test_v12_68k_scale_and_shortcut_diagnostics(self):
        diag = diagnose_longctx_v12_shortcuts(20270201)
        self.assertEqual(diag["doc_count"], 260)
        self.assertGreaterEqual(diag["est_token_counts"]["A"], 68_000)
        self.assertLessEqual(diag["est_token_counts"]["A"], 85_000)
        self.assertLess(diag["len_spread_pct"], 0.5)
        self.assertEqual(diag["first_8k_controlling_hits"], 0)
        self.assertEqual(diag["last_8k_controlling_hits"], 0)
        self.assertTrue(diag["ab_identical_when_dates_stripped"])

    def test_v12_mock_desktop_calibration_renders_all_9(self):
        self.assertEqual(len(MOCK_DESKTOP_CAL_SPECS), 9)
        for sp in MOCK_DESKTOP_CAL_SPECS:
            png, center, bbox = render_mock_desktop_calibration_png(sp)
            self.assertGreater(len(png), 5000)
            self.assertTrue(bbox[0] <= center[0] < bbox[2] and bbox[1] <= center[1] < bbox[3])

    def test_v12_programmatic_mutant_kill_matrix_35(self):
        km = run_v12_mutant_kill_matrix(20270201)
        self.assertGreaterEqual(len(km), 35)
        failed = [k for k, v in km.items() if not v]
        self.assertEqual(failed, [], f"Uncaught v1.2 mutants: {failed}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
