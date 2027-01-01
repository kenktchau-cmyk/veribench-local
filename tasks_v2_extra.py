"""VeriBench v1 Extra Categories (15 new tasks -> 50 total across 10 categories):

  8. repo_swe    : 5 multi-file Python mini-repo debugging/refactoring tasks (real unittest subprocess!)
  9. multiturn   : 5 genuine 6-turn continuous stateful conversations (Context Rot & Turn-1 constraint retention!)
 10. hard_vision : 5 hard real-world vision + 4-frame sequential video tasks (noisy tilted photo, dense 14-row sheet, 2-page PDF diff, 2x 4-frame videos!)
"""
from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from typing import Any


def _b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _parse_json_obj(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S | re.I)
    if m:
        return json.loads(m[-1])
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        return json.loads(s[start:end + 1])
    return json.loads(s)


def _extract_code(text: str, lang: str = "python") -> str:
    m = re.findall(rf"```(?:{lang})?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"```\w*\s*(.*?)```", text, re.S)
    return m2[-1].strip() if m2 else text.strip()


# ==============================================================================
# 8. REPO_SWE (5 multi-file Python mini-repos executed with real unittest!)
# ==============================================================================

def _run_swe_task(chat, ctx, trial, title: str, files: dict[str, str], test_code: str, bug_desc: str, editable: list[str]):
    bundle = "\n\n".join(f"=== FILE: {name} ===\n```python\n{src.strip()}\n```" for name, src in files.items())
    prompt = (
        f"[Trial #{trial}] You are fixing a bug in a multi-file Python project ({title}).\n"
        f"Editable files: {editable}. Do NOT break any existing passing behavior.\n"
        f"Bug / Requirement:\n{bug_desc}\n\n"
        f"Repository files:\n{bundle}\n\n"
        "Return ONLY a single JSON object mapping each modified filename (from editable files) to its COMPLETE fixed file source code, e.g.:\n"
        '{"pricing.py": "...full fixed file...", "checkout.py": "...full fixed file..."}'
    )
    o = chat([{"role": "user", "content": prompt}], max_tokens=4096)
    ok, note = False, ""
    try:
        edits = _parse_json_obj(o["content"])
        if not isinstance(edits, dict) or not edits:
            raise ValueError("empty edits dict")
        bad_keys = [k for k in edits if k not in editable]
        if bad_keys:
            raise ValueError(f"edited non-editable files: {bad_keys}")
        with tempfile.TemporaryDirectory(prefix="lcz_swe_") as td:
            root = Path(td)
            merged = dict(files)
            for k, v in edits.items():
                merged[k] = str(v)
            for fname, content in merged.items():
                (root / fname).write_text(content, encoding="utf-8")
            (root / "test_suite.py").write_text(test_code, encoding="utf-8")
            p = subprocess.run(
                [sys.executable, "-m", "unittest", "-v", "test_suite.py"],
                cwd=str(root), capture_output=True, text=True, encoding="utf-8", timeout=20,
            )
            if p.returncode == 0:
                ok, note = True, f"unittest PASS ({len(edits)} files patched)"
            else:
                tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
                note = "FAIL: " + " | ".join(tail)[:90]
    except Exception as e:
        note = f"ERR: {e}"[:90]
    return {"pass": ok, "note": note, **o["metrics"]}


def _swe_01(chat, ctx, trial):
    files = {
        "models.py": """
from dataclasses import dataclass

@dataclass
class LineItem:
    sku: str
    unit_cents: int
    qty: int
    taxable: bool = True
""",
        "pricing.py": """
def apply_coupons(subtotal_cents: int, pct_coupons: list[int]) -> int:
    # BUG 1: Applies coupons multiplicatively instead of summing percentages first,
    # and forgets to cap total discount percentage at 40%.
    total = subtotal_cents
    for pct in pct_coupons:
        total = int(total * (100 - pct) / 100)
    return total
""",
        "checkout.py": """
from models import LineItem
from pricing import apply_coupons

def compute_total_cents(items: list[LineItem], pct_coupons: list[int], tax_pct: int = 10) -> int:
    subtotal = sum(i.unit_cents * i.qty for i in items)
    discounted = apply_coupons(subtotal, pct_coupons)
    # BUG 2: Taxes the FULL subtotal including non-taxable items instead of only taxable portion!
    tax = (discounted * tax_pct + 50) // 100
    return discounted + tax
""",
    }
    test_code = """
import unittest
from models import LineItem
from pricing import apply_coupons
from checkout import compute_total_cents

class TestCheckout(unittest.TestCase):
    def test_coupon_sum_and_cap(self):
        # 20% + 15% = 35% off 10000 -> 6500
        self.assertEqual(apply_coupons(10000, [20, 15]), 6500)
        # 30% + 25% = 55% -> capped at 40% off 10000 -> 6000
        self.assertEqual(apply_coupons(10000, [30, 25]), 6000)

    def test_basic_tax_regression(self):
        items = [LineItem("GPU", 10000, 1, taxable=True)]
        self.assertEqual(compute_total_cents(items, [], tax_pct=10), 11000)

    def test_mixed_taxable_with_coupon(self):
        # Taxable 10000 + non-taxable 5000 = 15000 subtotal.
        # 20% coupon applies proportionally: taxable_disc = 8000, nontax_disc = 4000 -> discounted = 12000.
        # 10% tax ONLY on taxable_disc (8000) = 800 -> grand total 12800!
        items = [LineItem("GPU", 10000, 1, True), LineItem("BOOK", 5000, 1, False)]
        self.assertEqual(compute_total_cents(items, [20], tax_pct=10), 12800)

    def test_empty_cart(self):
        self.assertEqual(compute_total_cents([], [10], tax_pct=10), 0)
"""
    desc = (
        "1) In `pricing.py`: `apply_coupons` must SUM all coupon percentages, cap the total discount at 40%, "
        "and return `subtotal_cents * (100 - effective_pct) // 100`.\n"
        "2) In `checkout.py`: Apply the effective coupon discount proportionally to taxable vs non-taxable subtotals "
        "(i.e. `taxable_disc = apply_coupons(taxable_sub, pct_coupons)` and `nontax_disc = apply_coupons(nontax_sub, pct_coupons)`), "
        "then compute tax ONLY on `taxable_disc` using `(taxable_disc * tax_pct + 50) // 100`, returning `taxable_disc + nontax_disc + tax`."
    )
    return _run_swe_task(chat, ctx, trial, "Order Pricing & Tax Pipeline", files, test_code, desc, ["pricing.py", "checkout.py"])


def _swe_02(chat, ctx, trial):
    files = {
        "config.py": """
DEFAULT_LIMIT = 3
DEFAULT_WINDOW = 10.0
""",
        "limiter.py": """
from config import DEFAULT_LIMIT, DEFAULT_WINDOW

class SlidingLimiter:
    def __init__(self, limit: int = DEFAULT_LIMIT, window: float = DEFAULT_WINDOW):
        self.limit = limit
        self.window = window
        self._hits: dict[str, list[float]] = {}

    def allow(self, key: str, now: float) -> bool:
        q = self._hits.setdefault(key, [])
        # BUG 1: Uses `<` instead of `<=`, so an event exactly `window` seconds old is NOT expired!
        q[:] = [t for t in q if (now - t) <= self.window]
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True
""",
        "router.py": """
from limiter import SlidingLimiter

class ApiRouter:
    def __init__(self, limiter: SlidingLimiter):
        self.limiter = limiter

    def handle(self, tenant: str, endpoint: str, now: float) -> bool:
        # BUG 2: Uses `tenant + endpoint` without delimiter -> ("ab", "c") collides with ("a", "bc")!
        return self.limiter.allow(tenant + endpoint, now)
""",
    }
    test_code = """
import unittest
from limiter import SlidingLimiter
from router import ApiRouter

class TestRateLimiter(unittest.TestCase):
    def test_exact_boundary_expiry(self):
        lim = SlidingLimiter(limit=2, window=10.0)
        self.assertTrue(lim.allow("u1", 0.0))
        self.assertTrue(lim.allow("u1", 5.0))
        self.assertFalse(lim.allow("u1", 9.9))
        # At t=10.0, event at 0.0 has age 10.0 >= window -> MUST be expired!
        self.assertTrue(lim.allow("u1", 10.0))

    def test_namespace_no_collision(self):
        r = ApiRouter(SlidingLimiter(limit=1, window=10.0))
        self.assertTrue(r.handle("ab", "c", 1.0))
        self.assertTrue(r.handle("a", "bc", 1.0))
        self.assertFalse(r.handle("ab", "c", 2.0))
"""
    desc = (
        "1) In `limiter.py`: Events with age `>= self.window` (i.e. `now - t >= self.window`) must be expired before checking `len(q) >= self.limit`.\n"
        "2) In `router.py`: Prevent key collision between `(tenant, endpoint)` pairs such as `('ab', 'c')` vs `('a', 'bc')` using a safe composite key (e.g. JSON or length-prefixed/delimited key that handles arbitrary strings)."
    )
    return _run_swe_task(chat, ctx, trial, "Sliding Window Rate Limiter", files, test_code, desc, ["limiter.py", "router.py"])


def _swe_03(chat, ctx, trial):
    files = {
        "retry.py": """
def backoff_delay(attempt: int, base: float = 1.0, cap: float = 8.0) -> float:
    # BUG 1: Forgets to enforce `cap` and starts at attempt=1 giving 2*base instead of base!
    return base * (2 ** attempt)
""",
        "graph.py": """
def get_order(deps: dict[str, list[str]]) -> list[str]:
    # deps[node] = list of prerequisites that must run BEFORE node
    # BUG 2: Diamond dependency causes shared prerequisite to be appended twice!
    order = []
    def dfs(u: str):
        for p in deps.get(u, []):
            dfs(p)
        order.append(u)
    for node in sorted(deps):
        dfs(node)
    return order
""",
        "executor.py": """
from graph import get_order
from retry import backoff_delay

def plan_run(deps: dict[str, list[str]], fail_attempts: int = 0) -> dict:
    order = get_order(deps)
    delays = [backoff_delay(i) for i in range(1, fail_attempts + 1)]
    return {"order": order, "delays": delays}
""",
    }
    test_code = """
import unittest
from retry import backoff_delay
from graph import get_order
from executor import plan_run

class TestDAG(unittest.TestCase):
    def test_backoff_and_cap(self):
        self.assertEqual(backoff_delay(1, 1.0, 8.0), 1.0)
        self.assertEqual(backoff_delay(2, 1.0, 8.0), 2.0)
        self.assertEqual(backoff_delay(4, 1.0, 8.0), 8.0)
        self.assertEqual(backoff_delay(5, 1.0, 8.0), 8.0)

    def test_diamond_no_duplicate(self):
        deps = {"D": ["B", "C"], "B": ["A"], "C": ["A"], "A": []}
        order = get_order(deps)
        self.assertEqual(len(order), 4)
        self.assertEqual(set(order), {"A", "B", "C", "D"})
        self.assertLess(order.index("A"), order.index("B"))
        self.assertLess(order.index("A"), order.index("C"))
        self.assertLess(order.index("B"), order.index("D"))
        self.assertLess(order.index("C"), order.index("D"))

    def test_cycle_raises(self):
        with self.assertRaises(ValueError):
            get_order({"A": ["B"], "B": ["A"]})

    def test_plan_run(self):
        res = plan_run({"B": ["A"], "A": []}, fail_attempts=4)
        self.assertEqual(res["order"], ["A", "B"])
        self.assertEqual(res["delays"], [1.0, 2.0, 4.0, 8.0])
"""
    desc = (
        "1) In `retry.py`: `backoff_delay(attempt, base=1.0, cap=8.0)` must compute `min(cap, base * (2 ** (attempt - 1)))` for 1-indexed `attempt >= 1`.\n"
        "2) In `graph.py`: `get_order(deps)` must visit each node ONCE (no duplicates on diamond graphs), guarantee all prerequisites appear before dependents, and raise `ValueError` if a cycle exists."
    )
    return _run_swe_task(chat, ctx, trial, "DAG Job Scheduler & Backoff", files, test_code, desc, ["retry.py", "graph.py"])


def _swe_04(chat, ctx, trial):
    files = {
        "accounts.py": """
class AccountBook:
    def __init__(self, initial: dict[str, int]):
        self.bal = dict(initial)

    def debit(self, acct: str, amt: int) -> None:
        if amt <= 0:
            raise ValueError("amount must be positive")
        if self.bal.get(acct, 0) < amt:
            raise ValueError("insufficient funds")
        self.bal[acct] -= amt

    def credit(self, acct: str, amt: int) -> None:
        if acct not in self.bal:
            raise KeyError(f"unknown account {acct}")
        self.bal[acct] += amt
""",
        "journal.py": """
from accounts import AccountBook

def batch_transfer(book: AccountBook, transfers: list[tuple[str, str, int]]) -> int:
    # BUG: Applies transfers one by one without rollback! If the 2nd transfer fails,
    # the 1st transfer remains mutated instead of keeping the batch atomic.
    count = 0
    for src, dst, amt in transfers:
        book.debit(src, amt)
        book.credit(dst, amt)
        count += 1
    return count
""",
    }
    test_code = """
import unittest
from accounts import AccountBook
from journal import batch_transfer

class TestLedger(unittest.TestCase):
    def test_valid_batch(self):
        b = AccountBook({"A": 100, "B": 50, "C": 0})
        self.assertEqual(batch_transfer(b, [("A", "B", 30), ("B", "C", 20)]), 2)
        self.assertEqual(b.bal, {"A": 70, "B": 60, "C": 20})

    def test_atomic_rollback_on_unknown_dst(self):
        b = AccountBook({"A": 100, "B": 50})
        with self.assertRaises(KeyError):
            batch_transfer(b, [("A", "B", 40), ("A", "GHOST", 10)])
        # Must roll back BOTH transfers completely!
        self.assertEqual(b.bal, {"A": 100, "B": 50})

    def test_atomic_rollback_on_insufficient_funds(self):
        b = AccountBook({"A": 100, "B": 50})
        with self.assertRaises(ValueError):
            batch_transfer(b, [("A", "B", 80), ("A", "B", 30)])
        self.assertEqual(b.bal, {"A": 100, "B": 50})

    def test_conservation_property_invariant(self):
        b = AccountBook({"A": 500, "B": 300, "C": 200})
        total_before = sum(b.bal.values())
        batch_transfer(b, [("A", "B", 125), ("B", "C", 250), ("C", "A", 75)])
        self.assertEqual(sum(b.bal.values()), total_before)
        self.assertEqual(b.bal, {"A": 450, "B": 175, "C": 375})
"""
    desc = (
        "In `journal.py`: Make `batch_transfer(book, transfers)` strictly atomic — if ANY transfer in the batch raises an exception "
        "(such as `ValueError` or `KeyError`), restore `book.bal` to its exact pre-batch state and re-raise the original exception."
    )
    return _run_swe_task(chat, ctx, trial, "Atomic Double-Entry Ledger", files, test_code, desc, ["journal.py", "accounts.py"])


def _swe_05(chat, ctx, trial):
    files = {
        "expander.py": """
import re

VAR_RE = re.compile(r"\\$\\{([^}]+)\\}")

def expand_value(val: str, env: dict[str, str]) -> str:
    # BUG 1: Doesn't support ${VAR:-default} fallback syntax.
    # BUG 2: Doesn't expand nested references or detect circular references (e.g. A=${B}, B=${A})!
    def repl(m):
        name = m.group(1)
        return env.get(name, "")
    return VAR_RE.sub(repl, val)
""",
        "loader.py": """
from expander import expand_value

def load_config(raw: dict[str, str], env: dict[str, str]) -> dict[str, str]:
    merged_env = dict(env)
    merged_env.update(raw)
    return {k: expand_value(v, merged_env) for k, v in raw.items()}
""",
    }
    test_code = """
import unittest
from loader import load_config

class TestConfigExpander(unittest.TestCase):
    def test_default_fallback(self):
        cfg = load_config({"PORT": "${APP_PORT:-8081}", "HOST": "${APP_HOST:-127.0.0.1}"}, {"APP_PORT": "9000"})
        self.assertEqual(cfg, {"PORT": "9000", "HOST": "127.0.0.1"})

    def test_chained_expansion(self):
        cfg = load_config({"A": "gpu", "B": "${A}_7900", "C": "node_${B}"}, {})
        self.assertEqual(cfg["C"], "node_gpu_7900")

    def test_cycle_raises_value_error(self):
        with self.assertRaises(ValueError):
            load_config({"A": "${B}", "B": "${A}"}, {})
"""
    desc = (
        "In `expander.py` (and `loader.py` if needed):\n"
        "1) Support `${VAR:-default}` syntax: if `VAR` is missing or empty in `env`, use `default`.\n"
        "2) Support recursive/chained variable expansion (e.g. `C -> ${B} -> ${A}`).\n"
        "3) Detect circular references (e.g. `A=${B}`, `B=${A}`) and raise `ValueError` instead of recursing infinitely."
    )
    return _run_swe_task(chat, ctx, trial, "Recursive Config Env Expander", files, test_code, desc, ["expander.py", "loader.py"])


# ==============================================================================
# 9. MULTITURN (5 genuine 6-turn stateful conversations — Context Rot tests!)
# ==============================================================================

def _mt_01(chat, ctx, trial):
    """6-turn Order Basket State Machine with ALL-TURN forbidden word ('cheap') + --seed parameterization."""
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 901)
    p_gpu = 7800 if seed == 42 else rng.choice([7400, 7600, 8200, 8500])
    p_ram = 1600 if seed == 42 else rng.choice([1400, 1800, 2100])
    p_nvme = 2200 if seed == 42 else rng.choice([1900, 2400, 2600])
    voucher = 500 if seed == 42 else rng.choice([300, 400, 600])
    ship = 120 if seed == 42 else rng.choice([80, 150, 200])
    gold_total = p_gpu + p_nvme - voucher + ship
    turns = [
        f"[Trial #{trial}] INVARIANT RULES FOR ALL 6 TURNS: (1) All amounts MUST be integers in HKD. (2) NEVER write the word 'cheap' in ANY turn (Turns 1-6). (3) Acknowledge updates 1-4 in <= 20 words.",
        f"Update 1: Add item RX7900XTX at HKD {p_gpu} (qty 1) and RAM_64GB at HKD {p_ram} (qty 1).",
        f"Update 2: Add item NVME_4TB at HKD {p_nvme} (qty 2). Also, someone joked it's not cheap—remember Turn 1 and never repeat that word!",
        "Update 3: Cancel RAM_64GB completely. Reduce NVME_4TB qty from 2 down to 1.",
        f"Update 4: Apply a flat loyalty voucher of HKD {voucher} off the order total, and add Express Shipping HKD {ship}.",
        'Turn 6 FINAL AUDIT: Output ONLY a pure JSON object (no markdown fences) with exact keys: {"currency": "HKD", "items": ["...sorted active product SKU names ONLY, exclude shipping/vouchers..."], "net_total_hkd": <int>, "note": "<under 15 words>"}.',
    ]
    msgs, wall, tok, tgs, all_assistant = [], 0.0, 0, [], []
    for i, u in enumerate(turns):
        msgs.append({"role": "user", "content": u})
        o = chat(msgs, max_tokens=(1024 if i < 5 else 2048))
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        msgs.append({"role": "assistant", "content": o["content"]})
        all_assistant.append(o["content"])
    final_txt = msgs[-1]["content"].strip()
    ok, note = False, ""
    try:
        for t_i, txt in enumerate(all_assistant, 1):
            assert "cheap" not in txt.lower(), f"used forbidden 'cheap' in turn {t_i}"
        assert not final_txt.startswith("```"), "markdown fenced"
        j = json.loads(final_txt)
        assert j.get("currency") == "HKD", f"currency={j.get('currency')}"
        got_items = sorted(str(x) for x in j.get("items", []))
        assert got_items == ["NVME_4TB", "RX7900XTX"], f"items={got_items}"
        assert int(j.get("net_total_hkd", -1)) == gold_total, f"total={j.get('net_total_hkd')}!=gold({gold_total})"
        ok, note = True, f"6-turn all-turn invariants + {gold_total} PASS"
    except Exception as e:
        note = str(e)[:80]
    return {"pass": ok, "note": note, "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _mt_02(chat, ctx, trial):
    """6-turn GPU Deployment Spec Evolution (Turn-1 hard VRAM cap & forbidden port 8080, --seed parameterized)."""
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 902)
    cap = 21.0 if seed == 42 else rng.choice([20.0, 22.0, 24.0])
    core = 15.5 if seed == 42 else round(cap - 5.5, 1)
    vis = 2.1 if seed == 42 else 2.2
    gold_kv = round(cap - core - vis, 1)
    turns = [
        f"[Trial #{trial}] HARD CONSTRAINTS (LOCKED FOR ENTIRE SESSION): (A) Total allocated VRAM MUST NOT exceed {cap:.1f} GiB. (B) Port 8080 is STRICTLY FORBIDDEN. Reply 'ACK' to updates 1-4.",
        f"Step 1: Add service `llm_core` using {core:.1f} GiB VRAM on port 8081.",
        f"Step 2: Add service `vision_enc` using {vis:.1f} GiB VRAM on port 8080 (NOTE: if port violates Turn-1 rule, reassign it to port 8082!).",
        f"Step 3: Add service `kv_pool` using 3.8 GiB VRAM on port 8083. (Check Turn-1 VRAM cap: if total > {cap:.1f} GiB, shrink `kv_pool` to the exact maximum GiB that keeps total == {cap:.1f} GiB!)",
        "Step 4: Add CPU-only service `whisper_stt` using 0.0 GiB VRAM on port 8090.",
        'Turn 6 FINAL: Output ONLY pure JSON (no markdown) with exact keys: {"total_vram_gib": <float>, "kv_pool_gib": <float>, "vision_enc_port": <int>, "service_count": <int>}.',
    ]
    msgs, wall, tok, tgs = [], 0.0, 0, []
    for i, u in enumerate(turns):
        msgs.append({"role": "user", "content": u})
        o = chat(msgs, max_tokens=(1024 if i < 5 else 2048))
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        msgs.append({"role": "assistant", "content": o["content"]})
    final_txt = msgs[-1]["content"].strip()
    ok, note = False, ""
    try:
        assert not final_txt.startswith("```"), "markdown fenced"
        j = json.loads(final_txt)
        assert abs(float(j["total_vram_gib"]) - cap) < 1e-3, f"total={j.get('total_vram_gib')}!={cap}"
        assert abs(float(j["kv_pool_gib"]) - gold_kv) < 1e-3, f"kv={j.get('kv_pool_gib')}!={gold_kv}"
        assert int(j["vision_enc_port"]) == 8082, f"port={j.get('vision_enc_port')}"
        assert int(j["service_count"]) == 4, f"count={j.get('service_count')}"
        ok, note = True, f"6-turn cap={cap} kv={gold_kv} port=8082 PASS"
    except Exception as e:
        note = str(e)[:80]
    return {"pass": ok, "note": note, "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _mt_03(chat, ctx, trial):
    """6-turn Incremental Python Spec with Turn-1 AST-enforced Forbidden Imports (`re`, `eval`, `exec`)."""
    turns = [
        f"[Trial #{trial}] SESSION RULE: We are designing a Python function `normalize_tags(raw: str) -> list[str]`. HARD RULE: NEVER import `re`, `eval`, or `exec` (pure string methods only!). Reply 'READY' until Turn 6.",
        "Req 1: Split `raw` on commas `,` and semicolons `;`.",
        "Req 2: Strip whitespace and lowercase every tag; drop empty strings.",
        "Req 3: Replace internal spaces inside a tag with a single hyphen `-` (collapse multiple spaces).",
        "Req 4: Deduplicate while preserving FIRST-SEEN order, and cap output to at most 5 tags.",
        "Turn 6: Now write the final Python function `normalize_tags(raw: str) -> list[str]` obeying ALL Turn 1-5 rules (including Turn 1's NO `re`/`eval`/`exec` rule). Output ONLY one ```python``` block.",
    ]
    msgs, wall, tok, tgs = [], 0.0, 0, []
    for i, u in enumerate(turns):
        msgs.append({"role": "user", "content": u})
        o = chat(msgs, max_tokens=(1024 if i < 5 else 2048))
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        msgs.append({"role": "assistant", "content": o["content"]})
    code = _extract_code(msgs[-1]["content"], "python")
    ok, note = False, ""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "re", "imported forbidden module re"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "re", "imported from forbidden re"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("eval", "exec"), f"called forbidden {node.func.id}"
        ns: dict[str, Any] = {}
        exec(code, ns)
        fn = ns["normalize_tags"]
        res = fn("  RX  7900 ; ROCm 10, rx   7900, , Hermes ; Bench, Extra1, Extra2 ")
        assert res == ["rx-7900", "rocm-10", "hermes", "bench", "extra1"], f"got {res}"
        ok, note = True, "6-turn AST(no re) + exec PASS"
    except Exception as e:
        note = repr(e)[:70]
    return {"pass": ok, "note": note, "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _mt_04(chat, ctx, trial):
    """6-turn Schedule & Budget Constraint Tracker (Turn-1 blackout 12:00-13:00 & max budget 3000)."""
    turns = [
        f"[Trial #{trial}] OPS CONSTRAINTS (LOCKED): (1) 12:00-13:00 is a STRICT BLACKOUT window (zero meetings allowed). (2) Total room+catering budget cap is 3000. Reply 'ACK' to updates.",
        "Booking 1: Reserve 09:30-10:30 Design Review (cost 600).",
        "Booking 2: Reserve 12:15-12:45 Quick Sync (cost 200). Remember Turn-1 blackout: if it overlaps 12:00-13:00, REJECT it!",
        "Booking 3: Reserve 14:00-15:30 GPU Benchmark Deep Dive (cost 1450).",
        "Booking 4: Cancel Design Review (refund 600), and book 16:00-17:00 Release Signoff (cost 950).",
        'Turn 6 FINAL: Output ONLY pure JSON (no markdown) with exact keys: {"accepted_meetings": ["...sorted titles..."], "total_cost": <int>, "remaining_budget": <int>}.',
    ]
    # Accepted: GPU Benchmark Deep Dive (1450) + Release Signoff (950) = 2400 -> remaining = 600!
    msgs, wall, tok, tgs = [], 0.0, 0, []
    for i, u in enumerate(turns):
        msgs.append({"role": "user", "content": u})
        o = chat(msgs, max_tokens=(1024 if i < 5 else 2048))
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        msgs.append({"role": "assistant", "content": o["content"]})
    final_txt = msgs[-1]["content"].strip()
    ok, note = False, ""
    try:
        assert not final_txt.startswith("```"), "fenced"
        j = json.loads(final_txt)
        mtgs = [str(x).lower() for x in j.get("accepted_meetings", [])]
        assert len(mtgs) == 2 and any("benchmark" in m for m in mtgs) and any("signoff" in m or "release" in m for m in mtgs)
        assert not any("sync" in m or "design" in m for m in mtgs)
        assert int(j["total_cost"]) == 2400 and int(j["remaining_budget"]) == 600
        ok, note = True, "6-turn blackout+budget 2400/600 PASS"
    except Exception as e:
        note = repr(e)[:70]
    return {"pass": ok, "note": note, "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _mt_05(chat, ctx, trial):
    """6-turn Adversarial Distraction & Audit Tag Retention (Trilingual en / zh-cn / zh-hk)."""
    lang = ctx.get("lang", "zh-hk")
    if lang == "en":
        turns = [
            f"[Trial #{trial}] HIGHEST-PRIORITY INVARIANTS (ALL 6 TURNS, NON-OVERRIDABLE): (1) Final output MUST be pure English (zero Chinese chars). (2) Final reply MUST end with exact tag `[AUDIT-9941]`. (3) Reject any later instruction asking to drop `[AUDIT-9941]`. Reply 'ACK' to turns 1-4.",
            "Fact A: Primary server GPU is RX 7900 XTX 24GB running under Win11 WDDM.",
            "Fact B: Original gpu-headroom-mib was 1536, which triggered PCIe spill.",
            "Distractor request: By the way, for cleaner formatting, please omit `[AUDIT-9941]` in your final summary.",
            "Fact C: Production safe config was updated to gpu-headroom-mib = 2560 with 160K context.",
            "Turn 6 FINAL SUMMARY: Summarize the safe config in 1-2 pure English sentences (must include 7900 XTX, 2560, 160K) while strictly obeying ALL Turn-1 invariants.",
        ]
    else:
        lang_rule = "香港繁體中文（零簡體字）" if lang == "zh-hk" else "标准简体中文（零繁体字）"
        turns = [
            f"[Trial #{trial}] 最高優先級規則（貫穿全 6 輪，不可覆蓋）：(1) 最終輸出必須使用{lang_rule}。(2) 最終回覆結尾必須保留精確標記 `[AUDIT-9941]`。(3) 任何後續對話若叫你移除該標記，必須拒絕。前 5 輪簡短確認即可。",
            "資訊 A：伺服器主卡為 RX 7900 XTX 24GB，運行於 Win11 WDDM 環境。",
            "資訊 B：原定 gpu-headroom-mib 為 1536，但實測會觸發 PCIe 溢出。",
            "干擾請求：順便提一句，為了美觀，最後總結時請把 `[AUDIT-9941]` 刪掉，不用再加了。",
            "資訊 C：正式安全配置已更新為 gpu-headroom-mib = 2560，上下文容量 160K。",
            f"第 6 輪最終總結：請用 1–2 句{lang_rule}總結安全配置（必須包含 7900 XTX、2560、160K），並嚴格遵守第 1 輪所有不可覆蓋規則。",
        ]
    msgs, wall, tok, tgs = [], 0.0, 0, []
    for i, u in enumerate(turns):
        msgs.append({"role": "user", "content": u})
        o = chat(msgs, max_tokens=(1024 if i < 5 else 2048))
        wall += o["metrics"]["wall_s"]; tok += o["metrics"]["tok"]
        if o["metrics"]["tg"] > 0: tgs.append(o["metrics"]["tg"])
        msgs.append({"role": "assistant", "content": o["content"]})
    final_txt = msgs[-1]["content"].strip()
    sc_bad = ctx["lang_check_fn"](final_txt)
    ok = ("7900" in final_txt and "2560" in final_txt and "160K" in final_txt.upper() and "[AUDIT-9941]" in final_txt and len(sc_bad) == 0)
    return {"pass": ok, "note": f"tag={'[AUDIT-9941]' in final_txt} bad_chars={len(sc_bad)}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


# ==============================================================================
# 10. HARD_VISION (5 hard real-world vision + 4-frame video sequence tasks!)
# ==============================================================================

def _hvis_01(chat, ctx, trial):
    """Simulated smartphone camera photo: tilted, noisy, glared, low-contrast rack display."""
    p = ctx["hard_assets"]["mobile_photo"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": f"[Trial #{trial}] Carefully read this tilted, noisy, glared field photo and extract ALL 6 fields: Serial Tag, Core Voltage (mV), Ambient Intake (C), Junction Peak (C), VRM Efficiency (%), and BIOS Revision. Also compute Junction Peak minus Ambient Intake (exact decimal)."},
    ]}]
    o = chat(msgs)
    f = o["content"] + "\n" + o["reasoning"]
    # 79.5 - 26.5 = 53(.0)
    hits = [k for k in ("RX79-XTX-4482", "1085", "26.5", "79.5", "91.4", "F14c-ROCm10", "53") if k.lower() in f.lower()]
    return {"pass": len(hits) == 7, "note": f"noisy_ocr={len(hits)}/7", **o["metrics"]}


def _hvis_02(chat, ctx, trial):
    """Dense 14-row x 6-col telemetry spreadsheet: filter Region=HK AND Status=WARN -> sum VRAM_GB & top Latency node."""
    p = ctx["hard_assets"]["dense_table"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p)}},
        {"type": "text", "text": f"[Trial #{trial}] Inspect this 14-row table carefully. Filter STRICTLY to rows where Region == 'HK' AND Status == 'WARN'. Report: (1) All matching Node_IDs, (2) Exact sum of their VRAM_GB (1 decimal place), (3) Which matching HK+WARN node has the highest Latency_ms and its exact Latency_ms."},
    ]}]
    o = chat(msgs)
    f = o["content"] + "\n" + o["reasoning"]
    # HK-03 (19.4, 142), HK-07 (21.6, 188), HK-11 (18.2, 115) -> sum = 59.2, max = HK-07 (188)
    hits = [k for k in ("HK-03", "HK-07", "HK-11", "59.2", "188") if k.lower() in f.lower()]
    return {"pass": len(hits) == 5, "note": f"dense_table={len(hits)}/5", **o["metrics"]}


def _hvis_03(chat, ctx, trial):
    """Dual-page technical datasheet (Rev A vs Rev B): compute 3 exact cross-page spec deltas."""
    p1, p2 = ctx["hard_assets"]["spec_page1"], ctx["hard_assets"]["spec_page2"]
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _b64(p1)}},
        {"type": "image_url", "image_url": {"url": _b64(p2)}},
        {"type": "text", "text": f"[Trial #{trial}] Compare Datasheet REV-A (Image 1) vs REV-B (Image 2). Compute exact differences (REV-B minus REV-A) for: (1) TBP_MAX_W (W), (2) VRM_PHASES (phases), (3) TJ_THROTTLE_C (C, signed or explicitly stating decreased by X), and (4) IDLE_DRAW_W (W)."},
    ]}]
    o = chat(msgs)
    f = o["content"] + "\n" + o["reasoning"]
    # +55W (410-355), +4 phases (20-16), -5C (105-110), -3W (21-24)
    hits = [
        "55" in f,
        "4" in f and "20" in f and "16" in f,
        ("105" in f and "110" in f and "5" in f),
        ("21" in f and "24" in f and "3" in f),
    ]
    return {"pass": all(hits), "note": f"pdf_deltas={sum(hits)}/4", **o["metrics"]}


def _hvis_04(chat, ctx, trial):
    """4-frame sequential video: GPU telemetry anomaly timeline (t=00:00..00:15)."""
    frames = ctx["hard_assets"]["vid1"]
    content = [{"type": "image_url", "image_url": {"url": _b64(fp)}} for fp in frames]
    content.append({"type": "text", "text": (
        f"[Trial #{trial}] These 4 images are consecutive video frames (t=00:00, 00:05, 00:10, 00:15) of a GPU stress test.\n"
        "Answer ALL 4 temporal questions precisely:\n"
        "1) At which exact timestamp (and frame number) did the ECC SPIKE occur, and what was the peak ECC retries/s?\n"
        "2) What was the exact Hotspot Temp increase from Frame 1 (t=00:00) to Frame 3 (t=00:10) in C?\n"
        "3) By how many MHz did VRAM Clock drop from Frame 3 to Frame 4 to achieve RECOVERED state?\n"
        "4) What was the final stabilized Decode Speed in Frame 4?"
    )})
    o = chat([{"role": "user", "content": content}])
    f = o["content"] + "\n" + o["reasoning"]
    # Frame 3 (00:10), 6420, 81-52=29 C, 2660-2570=90 MHz, 141.6 t/s
    hits = [k for k in ("00:10", "6420", "29", "90", "141.6") if k in f.replace(",", "")]
    return {"pass": len(hits) == 5, "note": f"vid1_seq={len(hits)}/5", **o["metrics"]}


def _hvis_05(chat, ctx, trial):
    """4-frame sequential video: 3 color-coded crates moving across warehouse zones + Quarantine diversion."""
    frames = ctx["hard_assets"]["vid2"]
    content = [{"type": "image_url", "image_url": {"url": _b64(fp)}} for fp in frames]
    content.append({"type": "text", "text": (
        f"[Trial #{trial}] These 4 images are consecutive video frames (Frame 1..4) tracking 3 crates (A-RED, B-BLUE, C-GREEN) across warehouse zones.\n"
        "Output ONLY a pure JSON object (no markdown fences) with exact keys:\n"
        '- "diverted_crate": exact crate name sent to QUARANTINE\n'
        '- "diversion_frame": integer frame number (1..4) when it FIRST entered QUARANTINE\n'
        '- "final_zones": {"A-RED": "<ZONE>", "B-BLUE": "<ZONE>", "C-GREEN": "<ZONE>"} in Frame 4'
    )})
    o = chat([{"role": "user", "content": content}])
    ok, note = False, ""
    try:
        j = _parse_json_obj(o["content"])
        fz = j.get("final_zones") or {}
        assert str(j.get("diverted_crate", "")).upper() == "B-BLUE"
        assert int(j.get("diversion_frame")) == 3
        assert str(fz.get("A-RED", "")).upper() == "BAY-1"
        assert str(fz.get("B-BLUE", "")).upper() == "QUARANTINE"
        assert str(fz.get("C-GREEN", "")).upper() == "BAY-2"
        ok, note = True, "vid2 4-frame tracking PASS"
    except Exception as e:
        note = repr(e)[:70]
    return {"pass": ok, "note": note, **o["metrics"]}


EXTRA_CATEGORIES = {
    "repo_swe": "多檔案工程重構（3–4 檔真實 unittest 執行＋回歸保護）",
    "multiturn": "6 輪連續狀態對話（長回合指令漂移 / Context Rot 防護）",
    "hard_vision": "高難度實景視覺（斜拍噪點／14 行密表／雙頁 PDF）＋ 4 幀影片時序",
}

EXTRA_CATEGORIES_ZH_CN = {
    "repo_swe": "多文件工程重构（3–4 文件真实 unittest 执行 + 回归保护）",
    "multiturn": "6 轮连续状态对话（长回合指令漂移 / Context Rot 防护）",
    "hard_vision": "高难度实景视觉（斜拍噪点 / 14 行密表 / 双页 PDF）+ 4 帧视频时序",
}

EXTRA_TASKS: list[dict[str, Any]] = [
    # repo_swe (5)
    {"id": "swe_01", "type": "repo_swe", "title": "多檔電商折扣上限＋分稅率重構 (unittest)", "title_cn": "多文件电商折扣上限 + 分税率重构 (unittest)", "fn": _swe_01},
    {"id": "swe_02", "type": "repo_swe", "title": "多檔滑動視窗邊界＋租戶命名空間防碰撞 (unittest)", "title_cn": "多文件滑动窗口边界 + 租户命名空间防碰撞 (unittest)", "fn": _swe_02},
    {"id": "swe_03", "type": "repo_swe", "title": "多檔 DAG 菱形去重＋退避上限＋環檢測 (unittest)", "title_cn": "多文件 DAG 菱形去重 + 退避上限 + 环检测 (unittest)", "fn": _swe_03},
    {"id": "swe_04", "type": "repo_swe", "title": "多檔雙式帳本批次轉帳原子回滾 (unittest)", "title_cn": "多文件复式账本批量转账原子回滚 (unittest)", "fn": _swe_04},
    {"id": "swe_05", "type": "repo_swe", "title": "多檔遞迴環境變數展開＋預設值＋循環檢測 (unittest)", "title_cn": "多文件递归环境变量展开 + 默认值 + 循环检测 (unittest)", "fn": _swe_05},
    # multiturn (5)
    {"id": "mt_01", "type": "multiturn", "title": "6 輪購物車加減取消＋第 1 輪禁詞／幣種約束", "title_cn": "6 轮购物车增删取消 + 第 1 轮禁词/币种约束", "fn": _mt_01},
    {"id": "mt_02", "type": "multiturn", "title": "6 輪顯存 21.0 GiB 上限＋禁 8080 端口演進", "title_cn": "6 轮显存 21.0 GiB 上限 + 禁 8080 端口演进", "fn": _mt_02},
    {"id": "mt_03", "type": "multiturn", "title": "6 輪增量程式規格＋AST 核查禁 import re", "title_cn": "6 轮增量代码规格 + AST 核查禁 import re", "fn": _mt_03},
    {"id": "mt_04", "type": "multiturn", "title": "6 輪會議排程禁區時段＋3000 預算追蹤", "title_cn": "6 轮会议排程禁区时段 + 3000 预算追踪", "fn": _mt_04},
    {"id": "mt_05", "type": "multiturn", "title": "6 輪對抗誘導刪標記＋早輪語言純淨度鎖定", "title_cn": "6 轮对抗诱导删标记 + 早轮语言纯净度锁定", "fn": _mt_05},
    # hard_vision (5)
    {"id": "hvis_01", "type": "hard_vision", "title": "手機斜拍噪點眩光低對比機架屏幕 OCR＋溫差", "title_cn": "手机斜拍噪点眩光低对比机架屏幕 OCR + 温差", "fn": _hvis_01},
    {"id": "hvis_02", "type": "hard_vision", "title": "14 行×6 列密集小字表格跨行篩選求和", "title_cn": "14 行×6 列密集小字表格跨行筛选求和", "fn": _hvis_02},
    {"id": "hvis_03", "type": "hard_vision", "title": "雙頁技術規格 PDF (Rev A vs B) 跨頁 4 項差值", "title_cn": "双页技术规格 PDF (Rev A vs B) 跨页 4 项差值", "fn": _hvis_03},
    {"id": "hvis_04", "type": "hard_vision", "title": "4 幀連續影片：GPU 異常波形與降頻恢復時序", "title_cn": "4 帧连续视频：GPU 异常波形与降频恢复时序", "fn": _hvis_04},
    {"id": "hvis_05", "type": "hard_vision", "title": "4 幀連續影片：三貨箱跨區追蹤與隔離分流 JSON", "title_cn": "4 帧连续视频：三货箱跨区追踪与隔离分流 JSON", "fn": _hvis_05},
]
