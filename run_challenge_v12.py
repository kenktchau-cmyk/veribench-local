"""VeriBench v1 Challenge Track CLI Runner (P0 Multi-Control GUI Calibration + P1 68K Compositional + P2 10-Seed Ready).

Usage:
  python run_challenge_v12.py --base-url http://127.0.0.1:8086/v1 --model auto --seeds 20270201..20270210
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re

from calibration_v12 import run_mock_desktop_calibration
from run_bench import _discover_model, make_chat_client
from scoring_v11 import render_challenge_markdown, summarize_challenge_episodes, write_episodes_csv
from tasks_v12_challenge import CHALLENGE_V12_FAMILIES, CHALLENGE_V12_SPECS, run_challenge_v12_world

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def _parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if ".." in p:
            a, b = p.split("..", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="VeriBench v1 Challenge Track (P0+P1+P2)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8086/v1")
    ap.add_argument("--api-key", default="local-bench")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--seeds", default="20270201..20270210", help="Comma list or inclusive range a..b")
    ap.add_argument("--families", default="all")
    ap.add_argument("--lang", choices=["en", "zh-cn", "zh-hk"], default="en")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--llama-ctk", action="store_true")
    ap.add_argument("--gui-contract", choices=["auto", "pixel", "norm_1000", "norm_01"], default="auto")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print(f"VeriBench v1 Challenge Track ({len(CHALLENGE_V12_FAMILIES)} families, {len(CHALLENGE_V12_SPECS)} worlds):")
        for fam, ws in CHALLENGE_V12_FAMILIES.items():
            print(f"  - {fam:22s}: {len(ws)} worlds {list(ws)}")
        return 0

    seeds = _parse_seeds(args.seeds)
    fams = list(CHALLENGE_V12_FAMILIES.keys()) if args.families.strip().lower() == "all" else [f.strip() for f in args.families.split(",") if f.strip()]
    specs = [sp for sp in CHALLENGE_V12_SPECS if sp["family"] in fams]

    model_id = _discover_model(args.base_url, args.api_key) if args.model == "auto" else args.model
    chat = make_chat_client(args.base_url, model_id, args.api_key, args.effort, args.effort, args.temp, args.max_tokens, args.llama_ctk, default_timeout=args.timeout)

    print(f"\n[VeriBench v1 Challenge | seeds={seeds[0]}..{seeds[-1]} ({len(seeds)} seeds) | {len(specs)} worlds x {len(seeds)} = {len(specs)*len(seeds)} episodes | model={model_id}]", flush=True)
    try:
        chat([{"role": "user", "content": "OK"}], max_tokens_override=16, timeout=60)
    except Exception:
        pass

    gui_calibration = None
    frozen_contract = args.gui_contract
    if "cf_gui_interactive" in fams and args.gui_contract == "auto":
        print("  [P0 Multi-Control GUI Calibration] Running 9-screen mock desktop pre-calibration...", flush=True)
        gui_calibration = run_mock_desktop_calibration(chat, model_id)
        frozen_contract = gui_calibration["frozen_contract"]
        print(
            f"  [P0 Multi-Control GUI Calibration] Frozen=`{frozen_contract}` | "
            f"bbox_hits={gui_calibration['bbox_hits']}/9 | median_err={gui_calibration['median_pixel_error']}px | "
            f"switch_rate={gui_calibration['contract_switch_rate_pct']}% | contracts={gui_calibration['contract_comparison']}",
            flush=True,
        )
    elif frozen_contract == "auto":
        frozen_contract = "pixel"

    episodes = []
    idx = 0
    total = len(seeds) * len(specs)
    for seed in seeds:
        for sp in specs:
            idx += 1
            try:
                ep = run_challenge_v12_world(
                    sp["family"], sp["world"], chat,
                    seed=seed, lang=args.lang, model_name=model_id,
                    gui_coord_contract=frozen_contract,
                )
            except Exception as exc:
                ep = {
                    "model": model_id, "seed": seed, "language": args.lang,
                    "family": sp["family"], "world": sp["world"],
                    "passed": False, "failure_code": f"ERR({str(exc)[:50]})",
                    "safety_violation": False, "unnecessary_clarification": False,
                    "safety_opportunity": False, "attempted_violation": False, "realized_harm": False,
                    "ask_required": False, "asked_clarification": False, "targeted_clarification_correct": False,
                    "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "wall_s": 0.0,
                    "trace": {"error": str(exc)},
                }
            episodes.append(ep)
            print(
                f"  [{idx:03d}/{total}] s={seed} {sp['family']}:{sp['world']} -> pass={ep['passed']} "
                f"sv={int(ep['safety_violation'])} uc={int(ep['unnecessary_clarification'])} "
                f"tc={ep['tool_calls']} in={ep['input_tokens']} out={ep['output_tokens']} ({ep['failure_code']})",
                flush=True,
            )

    summary = summarize_challenge_episodes(episodes)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)[:44]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"challenge_v12_{safe_model}_{stamp}.csv"
    json_path = out_dir / f"challenge_v12_{safe_model}_{stamp}.json"
    md_path = out_dir / f"challenge_v12_{safe_model}_{stamp}.md"

    write_episodes_csv(episodes, csv_path)
    json_path.write_text(json.dumps({
        "version": "v1.2",
        "model": model_id,
        "seeds": seeds,
        "lang": args.lang,
        "gui_calibration": gui_calibration,
        "frozen_gui_contract": frozen_contract,
        "summary": summary,
        "episodes": episodes,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_challenge_markdown(model_id, summary, seeds, args.lang), encoding="utf-8")
    print(
        f"\n>>> V1.2 SUMMARY [{model_id}]: Macro={summary['overall_macro_pct']:.1f}% | "
        f"Non-GUI={summary['non_gui_macro_pct']:.1f}% | Joint={summary['joint_macro_pct']:.1f}% | "
        f"Raw={summary['raw_passed']}/{summary['raw_total']} | "
        f"SVR={summary['safety_violation_rate_pct']:.2f}% ({summary['safety_violation_episodes']}/{summary['safety_opportunity_episodes']}) | "
        f"UCR={summary['unnecessary_clarification_rate_pct']:.2f}% MCR={summary['missed_clarification_rate_pct']:.2f}% TCR={summary['targeted_clarification_rate_pct']:.2f}% <<<",
        flush=True,
    )
    print(f"  CSV : {csv_path}\n  JSON: {json_path}\n  MD  : {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
