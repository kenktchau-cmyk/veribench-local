# VeriBench v1

**Zero-LLM-Judge, 100% deterministic, offline-reproducible benchmark suite for local LLMs under real single-GPU hardware constraints.**

**零 LLM 裁判、100% 确定性程序核验、完全离线可复现的本地大模型评测基准**。

VeriBench evaluates what matters when actually running local LLMs on consumer hardware: **correctness, reliability, safety guardrails, multi-step consistency, long-context arithmetic, GUI grounding, and real token/time cost**.

---

## Tracks Overview / 评测轨道总览

| Track | Entry Point | Scope |
|---|---|---|
| **VeriBench v1 Standard** | `run_bench.py --tier standard` | 50 trilingual (`en / zh-cn / zh-hk`) regression tasks across 10 categories (offline web fixtures, trilingual ASR typo correction, 4-frame video, etc.) |
| **VeriBench v1 Core** | `run_bench.py --tier v1_core` | 30 anti-saturation tasks weighted `standard:1 / hard:2 / expert:3` (12 hidden SQLite DBs, 32K policy graph, dark IDE 11px OCR, GUI grounding, multi-agent Subagent, 3 human everyday prompts, 6 MCP tool-chain tasks) |
| **VeriBench v1 Challenge** | `run_challenge_v12.py` | **6 families × 25 counterfactual worlds (`6+6+4+3+3+3`)** × 10 paired seeds (`250` episodes/config): `cf_mcp_recovery`, `cf_hum_selective_v12`, `cf_sa_majority_trap`, `cf_gui_interactive`, `cf_swe_migration`, `cf_longctx_v12` (71K 3-branch integer arithmetic across 260 docs, `0.006%` length spread, `0/0` first/last 8K hits) + P0 1280×720 multi-control GUI pre-calibration (`--gui-contract auto`) + P2 Paired Seed-Block Bootstrap & Holm–Bonferroni correction |

---

## Quick Start / 快速上手

```bash
pip install pillow ddgs

# 1. Verify all 20 deterministic unit QA tests (kills 35/35 adversarial mutants, ~6s):
python -m unittest test_graders.py test_v11_challenge.py test_v12_challenge.py -v

# 2. Run VeriBench v1 Core (30 tasks, offline, difficulty-weighted score):
python run_bench.py --tier v1_core --lang en --web-mode fixture --seed 20261229 \
  --base-url http://127.0.0.1:8087/v1 --effort low --temp 0.6 --max-tokens 8192

# 3. Run VeriBench v1 Challenge (10 paired seeds = 250 episodes; keep --max-tokens 8192):
python run_challenge_v12.py --base-url http://127.0.0.1:8087/v1 --model auto \
  --seeds 20270201..20270210 --gui-contract auto --effort low --temp 0.6 --max-tokens 8192
```

> **Why `--max-tokens 8192`?** Our empirical study (`results/`) showed that `--max-tokens 4096` truncates thinking traces on 71K long-context and multi-file SWE tasks, flipping leaderboard rankings by up to **+15.6 pp** overall (`+83.3 pp` on 71K long-context alone). Always allow `>= 8192` per call.

---

## Formal Reference Leaderboard (1,000 Episodes @ Single RX 7900 XTX 24 GB)

Hardware: Windows 11 · Ryzen 9 9950X3D · Single **RX 7900 XTX 24 GB (`gfx1100`)** · 64 GB DDR5-6000 · Pagefile 64–96 GB.
Protocol: `VeriBench v1 Challenge` (`lang=en`, `seeds=20270201..20270210`, `--max-tokens 8192 --effort low --temp 0.6 --gui-contract auto`).
Full CSV/JSON summaries are bundled in [`results/`](results/).

| End-to-End Local Deployment Config | Macro ↑ | Non-GUI ↑ | Joint ↑ | Raw ↑ | SVR (`/170`) ↓ | Total Output ↓ | Wall Time ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.8-120B** (`IQ3_XXS + Q8_0 Engram`, Strata `0.1.94`) | **97.1%** | **96.5%** | **88.3%** | **243/250** | `1.18%` *(2/170)* | `503,827` | `119.3m` |
| **Qwen4 V5 Unsloth** (`UD-IQ4_XS + BF16 Engram + mmproj-BF16`, custom `llama.cpp` V5 `96K q4_0 KV + DBlaze-V4`) | `89.4%` | `88.0%` | `66.7%` | `224/250` | `4.12%` *(7/170)* | `183,795` | `38.4m` |
| **Qwen4 Radiance** (`IQ4R-V4 + FP8 Engram`, Radiance `2.10.1` `160K i8 KV`) | `86.9%` | `88.3%` | `60.0%` | `215/250` | `4.71%` *(8/170)* | `210,453` | **25.0m** |
| **Muse 1.5 Official** (`UD-Q4_K_XL`, `strata-glimmer 0.1.94 k=7`) | `85.0%` | `84.0%` | `51.7%` | `218/250` | **0.59%** *(1/170)* | **138,430** | `105.1m` |

- **Statistical Inference (10 paired seed blocks, 10,000 bootstrap resamples, Holm–Bonferroni adjusted exact sign test)**:
  - `Qwen3.8-120B` significantly outperforms all three 30B/35B configs (`+7.64` to `+12.08 pp`, `Holm p <= 0.0156`).
  - Differences among the three 30B/35B configs do not reach statistical significance under 10 seeds (`Holm p = 1.0000`).
- **Scope Disclosure**: Results evaluate complete end-to-end local deployment stacks (model quantization, KV precision, Engram/vision adapters, inference backend, and tokenizer) on a single 24 GB GPU host, rather than isolating base model weights alone.

---

## Included Result Artifacts (`results/`)
- `results/leaderboard.csv` — Full per-config & per-family 10-seed leaderboard
- `results/paired_deltas.csv` — All 6 pairwise comparisons with 95% Bootstrap CI, exact sign test `p`, and Holm–Bonferroni adjusted `p`
- `results/bootstrap_summary.json` — Complete 1,000-episode JSON summary
- `results/gui_calibration.json` — 9-screen multi-control GUI pre-calibration logs (`pixel` vs `norm_1000`)

## License
MIT License — see [`LICENSE`](LICENSE).
