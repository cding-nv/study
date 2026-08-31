"""LLM-driven synthesis: TL;DR + narrative + Deep Dive suggestions.

Reads env: ANTHROPIC_AUTH_TOKEN / ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL,
ANTHROPIC_MODEL. Falls back to a rules-based summary if disabled or fails.
"""
from __future__ import annotations
import json
import logging
from typing import Any

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一位 AI 行业观察分析师。用户每天会给你 9 个渠道当天收集到的原始条目 (论文、GitHub 活动、厂商博客、行业新闻等)。

你的任务:输出一段结构化的中文简报,帮助用户 (1) 5 分钟看完当天的 AI 行业动向,(2) 挑出值得当天深入研究的 1-3 个方向。

严格按以下 JSON 结构返回,不要任何 markdown 代码块围栏,不要多余的解释:
{
  "tldr": ["<第 1 条今日要事,60-120 汉字>", "<第 2 条>", "<第 3-5 条>"],
  "narrative": {
    "research": [
      {"text": "<一段自然中文分析,100-300 汉字,3-6 句。段中用 [1] [2] 这样的编号引用下面的 sources 数组;编号从 1 开始,顺序对应 sources 的顺序。>",
       "sources": [{"title": "<原始条目标题的简写, 8-30 字>", "url": "<必须是给到的条目里已有的真实 url>"}]}
    ],
    "inference_stack": [ {"text": "...", "sources": [...]} ],
    "vendor":          [ {"text": "...", "sources": [...]} ],
    "industry":        [ {"text": "...", "sources": [...]} ],
    "usage":           [ {"text": "...", "sources": [...]} ]
  },
  "deep_dive": [
    {"topic": "<方向名>", "why": "<为什么值得今天深入>", "starting_points": ["<url1>", "<url2>"], "search_prompt": "<用户可以复制到搜索引擎/AI 里的探索性 prompt>"}
  ]
}

## TL;DR 要求

- 5 条左右,每条 60-120 汉字,不是标签、不是标题,而是**一句完整的新闻 + 一句意义/影响**。示例(格式,不是内容):
  "阿里同日开源 Qwen3.8 27B 密集与 2.4T-A95B MoE,NVIDIA 立刻发布 GB300 NVL72 部署方案 — 开源模型首次触及'近前沿'级别,推理栈厂商配合节奏被压到发布当天。"
- 谁 / 做了什么 / 数字或参数 / 为什么重要,四要素尽量都覆盖。
- 优先能反映"跨源交叉"或"方向变化"的事件,而不是单个孤立发布。

## Narrative 要求

- 5 个 section 每个给 2-3 个 point (最多 3,宁少勿多);每个 point 是一**段完整分析**(100-200 汉字,3-5 句),不是一句判断,更不是标签或列表。
- 段落语言要有分析深度:提炼**跨源交叉信号 / 方向变化 / 差异对比 / 前因后果**,可以说"三条同向信号"、"厂商侧节奏 vs 研究侧节奏"、"从 X 转向 Y",而不要复述单条条目。
- 段中**必须**用 `[1]` `[2]` `[3]` 这样的方括号编号来引用 sources 数组里对应位置的条目。段落里可以引 1-4 处。编号从 1 开始,一个 point 的 sources 数组按段中首次出现的顺序排列。
- **禁止**在段落文本中出现完整 URL 或 markdown 链接,只允许 `[1]` `[2]` 这种编号标记。URL 只放在 sources 里。
- 每个 point 的 sources 数量 = 段中引用的编号数量,url 只能来自我给你的条目,**禁止编造 url**。

## Deep Dive 要求

- 数量按 config (默认 3)。starting_points 用真实 url。search_prompt 要具体、可复制粘贴到搜索引擎或另一个 AI 使用。

## 其他

- 用户是资深工程师,不要科普基础概念,直接讲判断、数字和差异。
- 优先挑跨 2+ 个源同时出现的信号来写。"""


def _try_import_sdk():
    try:
        import anthropic  # type: ignore
        return anthropic
    except ImportError:
        return None


def _build_user_content(payloads: dict[str, dict], keyword_trend: dict, deep_dive_count: int) -> str:
    """Compact the raw items into a token-friendly digest for the LLM."""
    lines: list[str] = [f"# 今日采集摘要  (需要 deep_dive 数量: {deep_dive_count})", ""]

    # keyword trend first — it's compact and high-signal
    lines.append("## 关键词跨源热度 (top 15)")
    for kw, hits, src_cnt in keyword_trend.get("top_keywords", []):
        lines.append(f"- {kw}: {hits} 次,{src_cnt} 个源")
    lines.append("")

    # per source
    for source_name, pl in payloads.items():
        if not pl.get("ok"):
            lines.append(f"## [{source_name}]  ⚠ FAILED: {pl.get('error')}")
            continue
        items = pl.get("items", [])
        if not items:
            lines.append(f"## [{source_name}]  (0 items)")
            continue
        lines.append(f"## [{source_name}]  ({len(items)} items, showing up to 25)")
        for it in items[:25]:
            title = (it.get("title") or "").replace("\n", " ")[:180]
            url = it.get("url") or ""
            summary = (it.get("summary") or "").replace("\n", " ")[:220]
            lines.append(f"- {title}\n  {url}\n  {summary}")
        lines.append("")

    return "\n".join(lines)


def _rules_fallback(payloads: dict[str, dict], keyword_trend: dict, deep_dive_count: int) -> dict:
    """Deterministic fallback if LLM is disabled or fails."""
    # TL;DR: pick top item from each of the most active sources
    tldr = []
    for src in ["huggingface", "github", "vendor_blogs", "arxiv", "reuters_tech"]:
        pl = payloads.get(src)
        if pl and pl.get("ok") and pl.get("items"):
            it = pl["items"][0]
            tldr.append(f"[{src}] {(it.get('title') or '')[:80]}")
        if len(tldr) >= 5:
            break

    def _top_from(source_prefix: str, n: int = 3) -> list[dict]:
        """Pull top-n items whose source starts with prefix, from any payload."""
        picked = []
        for pl in payloads.values():
            if not pl.get("ok"):
                continue
            for it in pl["items"]:
                if str(it.get("source", "")).startswith(source_prefix):
                    picked.append({
                        "title": (it.get("title") or "")[:60],
                        "url": it.get("url") or "",
                    })
                    if len(picked) >= n:
                        return picked
        return picked

    def _bucket(label: str, prefixes: list[str], n: int = 3) -> list[dict]:
        pts = []
        for pref in prefixes:
            srcs = _top_from(pref, n=2)
            if srcs:
                # Insert [1] [2] markers so the display shows numbered refs even in fallback
                refs = " ".join(f"[{i+1}]" for i in range(len(srcs)))
                pts.append({
                    "text": f"{label} — 本源 {pref} 近期条目 (规则回落,LLM 未生成分析)。相关条目见 {refs}。",
                    "sources": srcs,
                })
        return pts or [{"text": f"{label}: 本次无条目。", "sources": []}]

    narrative = {
        "research":        _bucket("研究前沿", ["huggingface_papers", "arxiv"]),
        "inference_stack": _bucket("推理栈",   ["github_release", "github_pr", "github_issue"]),
        "vendor":          _bucket("厂商信号", ["nvidia_dev_blog", "amd_rocm_blog", "deepmind_blog"]),
        "industry":        _bucket("产业与资金", ["reuters_tech", "theinformation", "semianalysis"]),
        "usage":           _bucket("使用趋势", ["openrouter_models", "openrouter_rankings", "huggingface_models"]),
    }

    # Deep Dive: pick top-2 keywords with most source diversity
    deep_dive = []
    for kw, hits, src_cnt in keyword_trend.get("top_keywords", [])[:deep_dive_count]:
        related_items = keyword_trend.get("keyword_items", {}).get(kw, [])
        urls = [it.get("url") for it in related_items[:3] if it.get("url")]
        deep_dive.append({
            "topic": kw,
            "why": f"在 {src_cnt} 个源中出现,共 {hits} 次,跨源信号较强。",
            "starting_points": urls,
            "search_prompt": f"从推理系统 / 论文 / 产业博客三个角度总结 {kw} 最近 2 周的进展与开源代码。",
        })

    return {
        "tldr": tldr or ["(规则版) 今日无高置信要事,请翻阅明细"],
        "narrative": narrative,
        "deep_dive": deep_dive,
        "_generated_by": "rules_fallback",
    }


def synthesize(payloads: dict[str, dict], keyword_trend: dict, cfg: dict) -> dict:
    llm_cfg = cfg.get("llm", {}) or {}
    if not llm_cfg.get("enabled", True):
        return _rules_fallback(payloads, keyword_trend, cfg.get("deep_dive_count", 3))

    env = cfg.get("_env", {}) or {}
    token = env.get("anthropic_token")
    if not token:
        log.warning("ANTHROPIC_AUTH_TOKEN not set — using rules fallback")
        return _rules_fallback(payloads, keyword_trend, cfg.get("deep_dive_count", 3))

    sdk = _try_import_sdk()
    if sdk is None:
        log.warning("anthropic sdk not installed — using rules fallback")
        return _rules_fallback(payloads, keyword_trend, cfg.get("deep_dive_count", 3))

    client_kwargs: dict[str, Any] = {"api_key": token}
    if env.get("anthropic_base_url"):
        client_kwargs["base_url"] = env["anthropic_base_url"]
    client = sdk.Anthropic(**client_kwargs)

    model = llm_cfg.get("model", "claude-sonnet-4-6")
    max_tokens = llm_cfg.get("max_tokens", 4096)
    deep_dive_count = cfg.get("deep_dive_count", 3)

    user_content = _build_user_content(payloads, keyword_trend, deep_dive_count)

    try:
        # Use streaming — non-streaming calls fail with a hard SDK error when
        # max_tokens is large enough that server-side inference may exceed 10 min.
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        ) as stream:
            resp = stream.get_final_message()
    except Exception as e:  # noqa: BLE001
        log.warning("LLM call failed (%s) — %s", type(e).__name__, e)
        if llm_cfg.get("fallback_to_rules", True):
            out = _rules_fallback(payloads, keyword_trend, deep_dive_count)
            out["_llm_error"] = f"{type(e).__name__}: {e}"
            return out
        raise

    text = "".join(getattr(b, "text", "") for b in resp.content).strip()
    stop_reason = getattr(resp, "stop_reason", None)
    usage = getattr(resp, "usage", None)
    log.info("LLM returned %d chars, stop_reason=%s, usage=%s", len(text), stop_reason, usage)
    parsed_obj = _extract_json(text)
    if parsed_obj is not None:
        parsed_obj.setdefault("_generated_by", f"llm:{model}")
        return parsed_obj

    log.warning("LLM returned unparseable text (%d chars, first 200): %s", len(text), text[:200])
    out = _rules_fallback(payloads, keyword_trend, deep_dive_count)
    # Keep the full raw so we can inspect truncation vs invalid JSON;
    # the reporter clips display but the JSON cache preserves it.
    out["_llm_raw"] = text
    out["_llm_error"] = f"json parse failed (raw {len(text)} chars, stop_reason={stop_reason})"
    return out


def _extract_json(text: str) -> dict | None:
    """Try several strategies to pull a JSON object out of the LLM response.
    Also attempts to repair a truncated tail (common when stop_reason=max_tokens).
    """
    import re
    if not text:
        return None
    candidates = []
    candidates.append(text.strip())
    fence = re.match(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL)
    if fence:
        candidates.append(fence.group(1).strip())
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first:last + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Truncated-tail repair: close open strings/arrays/objects, drop the last
    # partial element, then retry parsing. Handles stop_reason=max_tokens cases
    # where a big chunk of narrative *was* generated but the JSON is unclosed.
    if first != -1:
        body = text[first:]
        repaired = _repair_truncated_json(body)
        if repaired:
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    obj["_llm_truncated"] = True
                    return obj
            except json.JSONDecodeError:
                pass
    return None


def _repair_truncated_json(body: str) -> str | None:
    """Best-effort close of an unbalanced JSON body — for max_tokens truncation.
    Strategy: walk the body tracking string/escape state and bracket stack,
    trim any tail that ends inside a partial value/key, then append the closers.
    """
    in_str = False
    esc = False
    stack: list[str] = []
    last_safe_end = -1  # index just past a fully-committed value at top of a container
    for i, ch in enumerate(body):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                last_safe_end = i  # unlikely — whole object closed
        elif ch == "," and stack:
            # comma at container level → everything before it committed
            last_safe_end = i
    if not stack:
        return None  # nothing to repair
    trimmed = body[: last_safe_end + 1] if last_safe_end > 0 else body
    # Re-scan the trimmed prefix to compute the stack we actually need to close.
    in_str = False
    esc = False
    stack = []
    for ch in trimmed:
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch in "}]" and stack:
            stack.pop()
    if in_str:
        trimmed += '"'
    # Drop a dangling trailing comma before closing (JSON forbids it).
    tail = trimmed.rstrip()
    if tail.endswith(","):
        trimmed = tail[:-1]
    closers = "".join("}" if b == "{" else "]" for b in reversed(stack))
    return trimmed + closers
