# Changelog — VeriBench v1

## v1.0.0 (2026-12-31) — Unified Public Release
- Unified public branding to **VeriBench v1** (repository: `veribench-local`; Standard + Core 80Q track via `run_bench.py`, Challenge 25-world 10-seed track via `run_challenge_v12.py`).
- **P0**: 1280x720 multi-control mock desktop pre-calibration (`--gui-contract auto`) preventing dual-mode coordinate drift (`pixel` vs `norm_1000`).
- **P1**: 71K 3-branch compositional integer-arithmetic long-context family (`cf_longctx_v12`, 260 docs, `0.006%` length spread, `0/0` first/last 8K control hits) and selective clarification (`cf_hum_selective_v12`).
- **P2**: 10-seed formal evaluation (1,000 apples-to-apples episodes at `--max-tokens 8192`) with Paired Seed-Block Bootstrap (10,000 resamples) and Holm-Bonferroni multiple-comparison adjustment.
- **QA**: 20/20 deterministic unit tests passing; 35/35 programmatic adversarial mutants killed; zero LLM-as-a-Judge.
