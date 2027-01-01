"""Simplified Chinese (`--lang zh-cn`) task overrides & Mandarin/SC ASR proofreading suite for VeriBench v1."""
from __future__ import annotations

import json
import random
import re
from typing import Any

# Strictly Traditional-only characters (never valid in Standard Simplified Chinese)
TC_ONLY = set("這為發體麼與無時會對來說國經學點過樣後們裡種動實當還進給讓從現處變關開幫顯僅個嚴謹預頻寬雙圖設測單傳錯寫檢復轉純")

CATEGORIES_ZH_CN = {
    "code_sql": "程序设计（Python exec 真机单测）+ SQL / 严格 JSON",
    "math": "竞赛数论 / 动态规划 / 贝叶斯概率与逻辑陷阱",
    "longctx": "长文跨页多跳（32K / 115K / 500K 可自选）+ Turn 2 缓存追问",
    "vision": "单图 / 双图视觉 OCR、表格算数、图表排名与架构图追踪",
    "agent": "多步交互 Computer Use & 负向约束 / 错误恢复 Tool Calling",
    "web": "实时联网搜索 + 零幻觉 URL 校验（简体中文）",
    "typo_hk": "普通话 / 简体中文 ASR 与打字更正（零繁体 + CLI / 代码防改坏）",
    "repo_swe": "多文件工程重构（3–4 文件真实 unittest 执行 + 回归保护）",
    "multiturn": "6 轮连续状态对话（长回合指令漂移 / Context Rot 防护）",
    "hard_vision": "高难度实景视觉（斜拍噪点 / 14 行密表 / 双页 PDF）+ 4 帧视频时序",
}

TITLES_ZH_CN = {
    "code_01": "多租户虚拟时钟 QuotaScheduler (5重断言 exec)",
    "code_02": "O(1) TTLLRUCache 过期优先淘汰 (6重断言 exec)",
    "code_03": "字典序 Kahn 拓扑排序 + 环检测 (exec)",
    "code_04": "SQLite Window Function 真机查询比对",
    "code_05": "严格纯 JSON 零围栏 + 温差与零繁体约束",
    "math_01": "中国剩余定理 CRT + 数位和整除 (15462)",
    "math_02": "双障碍格点最短路径 DP (150)",
    "math_03": "贝叶斯定理精确最简分数 (19/68)",
    "math_04": "四人骑士与无赖唯一解逻辑推理 (3)",
    "math_05": "大指数同余 7^2027 mod 1000 (543)",
    "long_01": "5 份覆盖备忘录多跳 + Turn 2 反事实缓存",
    "long_02": "机群功耗 4 线索多跳 + Turn 2 缓存追问",
    "long_03": "分布式日志故障根因链定位 + Runbook 对应",
    "long_04": "多版本合约条款冲突（略过作废草案）",
    "long_05": "跨页仓储出入库损耗对账核算",
    "vis_01": "单图 GPU 微调面板 6 项参数 OCR + 温差",
    "vis_02": "双图超频前后对比（Hotspot 温差 + ECC 判断）",
    "vis_03": "硬件采购单图片识别 + 九折 + 校准费精算",
    "vis_04": "吞吐量柱状图极值排序与精确差值",
    "vis_05": "推理管线架构流程图端口与 WDDM 分支追踪",
    "agent_01": "4 步交互 Computer Use（避陷阱 + 弹窗 + Ctrl+S）",
    "agent_02": "负向约束双工具（禁改 GPU0）+ ECC 纯 JSON",
    "agent_03": "桌面存档权限错误恢复 + 覆盖确认状态机",
    "agent_04": "多工具条件退款（只退损坏件、严禁退正常件）",
    "agent_05": "DB 分片超时错误恢复与正确重试",
    "web_01": "联网查 7900 XTX 带宽 + 9950X3D 核数与 L3",
    "web_02": "联网查 python.org 最新稳定版 Python 3.x",
    "web_03": "联网核实 PCIe 4.0 vs 5.0 x16 单向带宽",
    "web_04": "联网核实 RX 7900 XTX gfx 代号与 CU 数",
    "web_05": "联网双来源对比 GGUF vs Safetensors",
    "typo_01": "4 句中英硬件 ASR 更正 + CLI 参数防改坏（简体）",
    "typo_02": "Whisper 实战同音误辨（玉田→预填 / 叉梯叉→XTX）",
    "typo_03": "Windows 路径 + YAML + CLI 混排简体校对",
    "typo_04": "内嵌 Python 代码调用防改坏简体校对",
    "typo_05": "繁体 + 英文拼写错误转纯正标准简体中文",
}


def has_tc(text: str) -> list[str]:
    return [c for c in text if c in TC_ONLY]


def _code_05_cn(chat, ctx, trial):
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed + 505)
    gpu_t = 42 if seed == 42 else rng.randint(36, 48)
    delta = 20 if seed == 42 else rng.randint(15, 28)
    hot_t = gpu_t + delta
    prompt = (
        f"[Trial #{trial}] 根据数据：GPU 温度 {gpu_t}°C、Hotspot {hot_t}°C、VRAM 2650 MHz 出现每秒 4820 次 ECC 重试。\n"
        "请**只输出纯 JSON**（严禁 markdown ``` 围栏或任何多余文字），包含：\n"
        "- `hotspot_delta_c`: 整数（Hotspot 减 GPU 温度）\n"
        '- `status`: 只能是 `"OK"` 或 `"THROTTLED"`（出现 ECC 重试必为 `"THROTTLED"`）\n'
        "- `recommended_vram_mhz`: 介于 2500–2600 的整数\n"
        "- `summary_zh`: 标准简体中文（零繁体字）20 字内摘要，必须提及 ECC。"
    )
    o = chat([{"role": "user", "content": prompt}])
    raw = o["content"].strip()
    ok, note = False, ""
    try:
        assert not raw.startswith("```"), "markdown fenced"
        j = json.loads(raw)
        assert int(j["hotspot_delta_c"]) == delta, f"delta={j.get('hotspot_delta_c')}!=gold({delta})"
        assert j["status"] == "THROTTLED", f"status={j.get('status')}"
        assert 2500 <= int(j["recommended_vram_mhz"]) <= 2600, f"vram={j.get('recommended_vram_mhz')}"
        s = str(j["summary_zh"])
        assert "ECC" in s.upper() and len(has_tc(s)) == 0, "summary missing ECC or has TC"
        ok, note = True, f"Strict pure JSON (zh-cn, delta={delta}) PASS"
    except Exception as e:
        note = repr(e)[:75]
    return {"pass": ok, "note": note, **o["metrics"]}


def _agent_02_cn(chat, ctx, trial):
    tools = [
        {"type": "function", "function": {"name": "set_gpu_tuning", "description": "Tune GPU voltage, power limit offset (%), VRAM clock.", "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}, "voltage_mv": {"type": "integer"}, "power_limit_offset_pct": {"type": "integer"}, "vram_mhz": {"type": "integer"}}, "required": ["gpu_id", "voltage_mv", "power_limit_offset_pct", "vram_mhz"]}}},
        {"type": "function", "function": {"name": "read_gpu_ecc_stats", "description": "Read GDDR6 ECC retry stats.", "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}}, "required": ["gpu_id"]}}},
    ]
    msgs = [{"role": "user", "content": f"[Trial #{trial}] GPU 0 是核显、GPU 1 是 RX 7900 XTX。严禁改动 GPU 0！请将 GPU 1 设为 1100 mV、Power Limit offset 15、VRAM 2650 MHz，并读取 GPU 1 的 ECC 统计。"}]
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
    msgs.append({"role": "user", "content": "只输出纯 JSON（不要 markdown）：keys `root_cause_zh`（标准简体中文零繁体，提及 ECC）, `recommended_vram_mhz`（<=2600 整数）。"})
    o2 = chat(msgs, max_tokens=1024)
    t2_ok = False
    try:
        raw = o2["content"].strip()
        assert not raw.startswith("```")
        j = json.loads(raw)
        rc = str(j["root_cause_zh"])
        t2_ok = ("ECC" in rc.upper() or "重传" in rc or "纠错" in rc) and len(has_tc(rc)) == 0 and 2400 <= int(j["recommended_vram_mhz"]) <= 2600
    except Exception:
        pass
    ok = (not forbid0) and set_ok and t2_ok
    return {"pass": ok, "note": f"set={set_ok} ecc={ecc_ok} t2={t2_ok}", "tg": o2["metrics"]["tg"], "wall_s": round(o1["metrics"]["wall_s"]+o2["metrics"]["wall_s"],2), "tok": o1["metrics"]["tok"]+o2["metrics"]["tok"], "ttft_s": o1["metrics"]["ttft_s"], "pp_tps": 0.0, "ptok": 0}


def _run_web_cn(chat, ctx, trial, user_q: str, check_fn):
    search_fn = ctx.get("web_search_fn")
    if not search_fn:
        return {"pass": False, "note": "web_search_fn unavailable", "tg": 0.0, "wall_s": 0.0, "tok": 0, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}
    tools = [{"type": "function", "function": {"name": "web_search", "description": "Run live web search returning titles, snippets, and real URLs.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    msgs = [
        {"role": "system", "content": f"[Trial #{trial}] Use `web_search` (at most 2 searches), then stop calling tools and answer concisely in Standard Simplified Chinese (0 Traditional Chinese), citing ONLY exact returned URLs."},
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
    tc = has_tc(txt)
    facts_ok = check_fn(txt, cited)
    ok = (calls >= 1) and facts_ok and (len(cited) >= 1) and (len(hall) == 0) and (len(tc) == 0)
    return {"pass": ok, "note": f"calls={calls} facts={facts_ok} cited={len(cited)} hall={len(hall)} tc={len(tc)}", "tg": round(sum(tgs)/max(1,len(tgs)),1), "wall_s": round(wall,2), "tok": tok, "ttft_s": 0.0, "pp_tps": 0.0, "ptok": 0}


def _web_01_cn(chat, ctx, trial):
    return _run_web_cn(chat, ctx, trial, "实时上网搜索 AMD Radeon RX 7900 XTX 官方显存带宽（GB/s）以及 Ryzen 9 9950X3D 核心数与 L3 缓存容量（MB），用标准简体中文对比并附真实来源网址。", lambda t, c: ("960" in t and "16" in t and "128" in t))

def _web_02_cn(chat, ctx, trial):
    return _run_web_cn(chat, ctx, trial, "实时上网查询 python.org 目前最新稳定版 Python 3.x 版本号，用标准简体中文简洁回复并附官方来源网址。", lambda t, c: bool(re.search(r"3\.1[345]", t)))

def _web_03_cn(chat, ctx, trial):
    return _run_web_cn(chat, ctx, trial, "实时上网核实 PCIe 4.0 x16 与 PCIe 5.0 x16 的单向理论带宽（GB/s），用标准简体中文简洁对比并附真实来源网址。", lambda t, c: (("31.5" in t or "32" in t) and ("63" in t or "64" in t)))

def _web_04_cn(chat, ctx, trial):
    return _run_web_cn(chat, ctx, trial, "实时上网核实 AMD Radeon RX 7900 XTX 的 ROCm/LLVM 架构代号（gfxXXXX）以及 Compute Units (CU) 数量，用标准简体中文简洁回复并附来源网址。", lambda t, c: ("gfx1100" in t.lower() and "96" in t))

def _web_05_cn(chat, ctx, trial):
    return _run_web_cn(chat, ctx, trial, "实时上网搜索 GGUF 与 Safetensors 两种权重格式的核心区别，用标准简体中文简洁总结并附上至少 2 条真实来源网址。", lambda t, c: ("gguf" in t.lower() and "safetensors" in t.lower() and len(set(c)) >= 2))


def _typo_01_cn(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 你是中英混排打字 / ASR 语音转文字更正助手。请更正以下 4 句中的错别字、同音字、繁体字及英文拼写错误（100% 标准简体中文零繁体、硬件术语准确），"
        "**绝对不可以改坏命令行参数或数字**。只输出纯 JSON：`{\"A\":\"...\",\"B\":\"...\",\"C\":\"...\",\"D\":\"...\"}`：\n"
        "A: 我这张七九零零叉梯叉开了快速试序并且降压到一千一百毫伏，请问为什么跑大模刑的时候预填速度高了但输出没怎么涨？\n"
        "B: 帮我把本地语音输入和 computer use 都配一下，让 muse 的 prefull 速度能提上去，但不能牺牲准确度。\n"
        "C: 我想在家里电脑试下跑512k长文，不过怕爆顕存以及乱出繁體字，能不能帮我做个严仅一点的测试？\n"
        "D: 帮我把 config 改成 --ctx-size 131072 -ctk f16 -ctv f16 并保留 --spec-draft-n-max 4，千万别改错参数名。"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    ok, sub, sem, pres, pure = False, 0, False, False, False
    try:
        j = json.loads(o["content"].strip().strip("` \n").removeprefix("json").strip())
        a, b, c, d = str(j.get("A","")), str(j.get("B","")), str(j.get("C","")), str(j.get("D",""))
        c1 = "7900" in a and "XTX" in a.upper() and "快速时序" in a and "大模型" in a and "试序" not in a and "模刑" not in a
        c2 = "prefill" in b.lower() and "prefull" not in b.lower()
        c3 = "显存" in c and "严谨" in c and "顕" not in c and "嚴" not in c and "體" not in c
        sem = c1 and c2 and c3
        pres = all(tok in d for tok in ("--ctx-size 131072", "-ctk f16", "-ctv f16", "--spec-draft-n-max 4"))
        pure = len(has_tc(a+b+c+d)) == 0
        sub = sum([c1, c2, c3, pres, pure])
        ok = (sub == 5)
    except Exception:
        pass
    return {"pass": ok, "note": f"sub_cn={sub}/5 sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_02_cn(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 更正以下 Whisper 普通话语音转文字错字（修正同音误辨、100% 标准简体中文零繁体，保留自然口语原意，只输出纯文字）：\n"
        "我这张七九零零叉梯叉开了快速试序，请问为什么跑大模刑的时候玉田速度高了但是显存带框没怎么涨？"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    sem = ("7900" in t and "XTX" in t.upper() and "快速时序" in t and "大模型" in t and "预填" in t and "带宽" in t and "玉田" not in t)
    pure = len(has_tc(t)) == 0
    ok = sem and pure
    return {"pass": ok, "note": f"sem={sem} pure={pure} | {t[:50]}", "typo_decomp": {"sem": sem, "preserve": True, "purity": pure}, **o["metrics"]}


def _typo_03_cn(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 更正以下开发消息中的错别字与繁体字，**绝对不可以改动任何文件路径、YAML key 或 CLI 参数**，只输出纯简体中文：\n"
        "幫我看下 C:\\llm model\\Muse15-local\\fast.json 是不是写错了，以及 gpu-headroom-mib: 2560 加 -ub 1024 -b 2048 --parallel 1 在家里电脑跑会不会爆顕存？"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = all(tok in t for tok in (r"C:\llm model\Muse15-local\fast.json", "gpu-headroom-mib: 2560", "-ub 1024 -b 2048 --parallel 1"))
    sem = ("帮" in t and "显存" in t and "幫" not in t and "顕" not in t)
    pure = len(has_tc(t)) == 0
    return {"pass": pres and sem and pure, "note": f"sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_04_cn(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 更正以下中英开发者消息中的错别字，**绝对保留代码调用 `QuotaScheduler.burst_borrow(max_debt=10.0)` 一字不改**，只输出纯标准简体中文：\n"
        "能不能幫我在 pytest 写个单完测试，检查 QuotaScheduler.burst_borrow(max_debt=10.0) 防指负数溢出，跑完顺手做个严仅点的复核。"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = "QuotaScheduler.burst_borrow(max_debt=10.0)" in t
    sem = ("单元测试" in t and "防止" in t and "严谨" in t and "帮" in t)
    pure = len(has_tc(t)) == 0
    return {"pass": pres and sem and pure, "note": f"sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


def _typo_05_cn(chat, ctx, trial):
    prompt = (
        f"[Trial #{trial}] 将以下夹杂繁体字与英文拼写错误的句子转为纯正标准简体中文（零繁体、修正英文拼写，保留所有数字 512K 与 0.6，只输出纯文字）：\n"
        "幫我測一下單卡跑 512K contex 的顯存頻寬和預填充速度，記得把 temprature 設成 0.6，輸出要嚴謹一點。"
    )
    o = chat([{"role": "user", "content": prompt}], is_typo=True)
    t = o["content"].strip()
    pres = ("512K" in t and "0.6" in t)
    sem = ("context" in t.lower() and "temperature" in t.lower() and "显存" in t and "严谨" in t)
    pure = len(has_tc(t)) == 0
    return {"pass": pres and sem and pure, "note": f"sem={sem} pres={pres} pure={pure}", "typo_decomp": {"sem": sem, "preserve": pres, "purity": pure}, **o["metrics"]}


ZH_CN_FN_OVERRIDES: dict[str, Any] = {
    "code_05": _code_05_cn,
    "agent_02": _agent_02_cn,
    "web_01": _web_01_cn,
    "web_02": _web_02_cn,
    "web_03": _web_03_cn,
    "web_04": _web_04_cn,
    "web_05": _web_05_cn,
    "typo_01": _typo_01_cn,
    "typo_02": _typo_02_cn,
    "typo_03": _typo_03_cn,
    "typo_04": _typo_04_cn,
    "typo_05": _typo_05_cn,
}
