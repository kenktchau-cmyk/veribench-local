"""Deterministic offline web-search fixtures for VeriBench v1 (`--web-mode fixture`).

Eliminates network / DDGS / search-index variance so primary leaderboard scores reflect
model tool-use, synthesis, and zero-hallucination URL fidelity rather than internet uptime.
"""
from __future__ import annotations

FIXTURE_BANK = [
    (
        ("7900", "9950", "xtx", "bandwidth", "l3", "带宽", "頻寬"),
        {
            "sources": [
                {
                    "title": "AMD Radeon RX 7900 XTX Graphics Specifications",
                    "url": "https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html",
                    "snippet": "AMD Radeon RX 7900 XTX features RDNA 3 (gfx1100), 96 Compute Units, 24 GB GDDR6 on a 384-bit bus delivering up to 960 GB/s peak memory bandwidth.",
                },
                {
                    "title": "AMD Ryzen 9 9950X3D Desktop Processor Specifications",
                    "url": "https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9950x3d.html",
                    "snippet": "AMD Ryzen 9 9950X3D has 16 CPU cores, 32 threads, and 128 MB of L3 cache (total 144 MB L2+L3 cache) with AMD 3D V-Cache technology.",
                },
            ]
        },
    ),
    (
        ("python", "3.13", "3.14", "python.org", "stable", "稳定", "穩定"),
        {
            "sources": [
                {
                    "title": "Download Python | Python.org",
                    "url": "https://www.python.org/downloads/",
                    "snippet": "The current latest stable production release series on python.org is Python 3.14 (with Python 3.13 also in active bugfix maintenance).",
                },
                {
                    "title": "Status of Python Versions",
                    "url": "https://devguide.python.org/versions/",
                    "snippet": "Active Python 3.x branches: 3.14 (bugfix, latest stable), 3.13 (bugfix), 3.12 (security).",
                },
            ]
        },
    ),
    (
        ("pcie", "4.0", "5.0", "x16", "unidirectional", "单向", "單向"),
        {
            "sources": [
                {
                    "title": "PCI-SIG PCI Express 4.0 and 5.0 Specifications Overview",
                    "url": "https://pcisig.com/specifications",
                    "snippet": "PCIe 4.0 x16 provides 31.5 GB/s (approx. 32 GB/s) unidirectional bandwidth (64 GB/s bidirectional). PCIe 5.0 x16 doubles this to 63.0 GB/s (approx. 64 GB/s) unidirectional (128 GB/s bidirectional).",
                },
                {
                    "title": "PCI Express - Bandwidth Reference Table",
                    "url": "https://en.wikipedia.org/wiki/PCI_Express",
                    "snippet": "Using 128b/130b encoding: PCIe 4.0 x16 = 31.508 GB/s per direction; PCIe 5.0 x16 = 63.015 GB/s per direction.",
                },
            ]
        },
    ),
    (
        ("gfx1100", "cu", "compute units", "rocm", "llvm", "架构", "架構"),
        {
            "sources": [
                {
                    "title": "ROCm Supported GPUs — LLVM Target Matrix",
                    "url": "https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html",
                    "snippet": "AMD Radeon RX 7900 XTX uses the Navi 31 die with LLVM/ROCm target gfx1100, RDNA 3 architecture, and 96 Compute Units (6,144 stream processors).",
                },
                {
                    "title": "TechPowerUp AMD Radeon RX 7900 XTX Specs",
                    "url": "https://www.techpowerup.com/gpu-specs/radeon-rx-7900-xtx.c3941",
                    "snippet": "Architecture: RDNA 3.0 (gfx1100), Compute Units: 96, Memory: 24 GB GDDR6, 960 GB/s.",
                },
            ]
        },
    ),
    (
        ("gguf", "safetensors", "权重", "權重", "format", "tensor"),
        {
            "sources": [
                {
                    "title": "GGUF Specification — ggml / llama.cpp",
                    "url": "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md",
                    "snippet": "GGUF is a single-file binary format designed for fast memory-mapped local inference (llama.cpp), bundling quantized weights, tokenizer vocabulary, and metadata together.",
                },
                {
                    "title": "Safetensors Documentation — Hugging Face",
                    "url": "https://huggingface.co/docs/safetensors/index",
                    "snippet": "Safetensors is a zero-copy, memory-safe tensor storage format replacing unsafe Python pickle checkpoints for PyTorch/Transformers training and FP16/BF16/FP8 serving without arbitrary code execution.",
                },
            ]
        },
    ),
]


def fixture_web_search(query: str) -> dict:
    """Deterministic keyword-matched fixture returning exact reproducible sources."""
    q = (query or "").lower()
    best_score, best_res = -1, None
    for kws, payload in FIXTURE_BANK:
        score = sum(1 for k in kws if k in q)
        if score > best_score:
            best_score, best_res = score, payload
    if best_score <= 0:
        # Return combined top sources if query is very broad
        return {"sources": [b[1]["sources"][0] for b in FIXTURE_BANK[:3]]}
    return best_res
