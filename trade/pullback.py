"""Causal pullback event study. Run --help; methodology lives in README.md."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
VERSION = "pullback-v1"


@dataclass(frozen=True)
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0


@dataclass(frozen=True)
class Config:
    atr_days: int = 14
    trend_days: int = 200
    reversal_atr: float = 1.5
    min_impulse_atr: float = 4.0
    retrace_min: float = 0.25
    retrace_max: float = 0.75
    horizon: int = 20
    cost_bps: float = 10.0  # EACH side, including spread/slippage/commission
    stop_buffer_atr: float = 0.25
    target_r: float = 2.0


def validate(bars):
    if not bars:
        raise ValueError("No prices found")
    previous = ""
    for b in bars:
        date.fromisoformat(b.date)
        if b.date <= previous:
            raise ValueError("Dates must be unique and strictly increasing")
        prices = (b.open, b.high, b.low, b.close)
        if not all(math.isfinite(x) and x > 0 for x in prices):
            raise ValueError(f"Invalid price on {b.date}")
        if b.low > min(b.open, b.close) + 1e-8 or b.high < max(b.open, b.close) - 1e-8:
            raise ValueError(f"OHLC inconsistency on {b.date}")
        previous = b.date


def yahoo_bars(payload):
    chart = payload.get("chart", {})
    if chart.get("error") or not chart.get("result"):
        raise ValueError(f"Yahoo response error: {chart.get('error')}")
    result = chart["result"][0]
    q = result["indicators"]["quote"][0]
    adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    bars = []
    for i, timestamp in enumerate(result["timestamp"]):
        vals = [q[k][i] for k in ("open", "high", "low", "close")]
        if any(v is None for v in vals) or adjusted[i] is None:
            raise ValueError("Missing OHLC/adjusted price; inspect source instead of silently dropping rows")
        # Yahoo quote OHLC already accounts for splits. Apply dividend adjustment
        # to ALL four prices; do not divide by split ratios a second time.
        factor = adjusted[i] / vals[3]
        d = datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()
        bars.append(Bar(d, *(float(v * factor) for v in vals), float(q["volume"][i] or 0)))
    validate(bars)
    return bars


def download(symbol, start, end, cache, refresh=False):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{symbol}_{start}_{end}.json"
    if refresh or not path.exists():
        params = {
            "period1": int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp()),
            "period2": int(datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp()),
            "interval": "1d", "events": "div,splits",
        }
        response = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=40,
        )
        response.raise_for_status()
        payload = response.json()
        yahoo_bars(payload)  # Validate before committing the cache.
        path.write_text(json.dumps(payload), encoding="utf-8")
    raw = path.read_bytes()
    bars = [b for b in yahoo_bars(json.loads(raw)) if start <= b.date < end]
    return bars, {"source": "Yahoo chart: adjusted OHLC", "path": str(path),
                  "sha256": hashlib.sha256(raw).hexdigest()}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        bars = [Bar(r["date"], *(float(r[k]) for k in ("open", "high", "low", "close")),
                    float(r.get("volume") or 0)) for r in csv.DictReader(f)]
    validate(bars)
    return bars


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if not fields:
        fields = list(rows[0]) if rows else ["status"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def features(bars, cfg):
    """Trailing arithmetic ATR and SMA: no centered windows or future values."""
    c = np.array([b.close for b in bars])
    tr = np.array([max(b.high - b.low,
                       abs(b.high - bars[max(0, i - 1)].close),
                       abs(b.low - bars[max(0, i - 1)].close)) for i, b in enumerate(bars)])
    atr = np.full(len(bars), np.nan)
    sma = np.full(len(bars), np.nan)
    for i in range(len(bars)):
        if i >= cfg.atr_days - 1:
            atr[i] = np.mean(tr[i - cfg.atr_days + 1:i + 1])
        if i >= cfg.trend_days - 1:
            sma[i] = np.mean(c[i - cfg.trend_days + 1:i + 1])
    return atr, sma


def detect(bars, cfg):
    """Online close-based directional change; emitted pivots/signals never repaint."""
    atr, sma = features(bars, cfg)
    pivots, signals = [], []
    warm = max(cfg.trend_days, cfg.atr_days) - 1
    if len(bars) <= warm:
        return pivots, signals, atr, sma
    low_i = high_i = extreme = warm
    direction = 0
    for i in range(warm + 1, len(bars)):
        p = bars[i].close
        # Threshold known at the PREVIOUS close, before this day's move.
        threshold = cfg.reversal_atr * atr[i - 1]
        if not math.isfinite(threshold) or threshold <= 0:
            continue
        kind = None
        if direction == 0:
            if p < bars[low_i].close:
                low_i = i
            if p > bars[high_i].close:
                high_i = i
            if p - bars[low_i].close >= threshold:
                kind, pivot_i, direction, extreme = "low", low_i, 1, i
            elif bars[high_i].close - p >= threshold:
                kind, pivot_i, direction, extreme = "high", high_i, -1, i
        elif direction == 1:
            if p > bars[extreme].close:
                extreme = i
            elif bars[extreme].close - p >= threshold:
                kind, pivot_i, direction, extreme = "high", extreme, -1, i
        else:
            if p < bars[extreme].close:
                extreme = i
            elif p - bars[extreme].close >= threshold:
                kind, pivot_i, direction, extreme = "low", extreme, 1, i
        if kind is None:
            continue
        pivot = {"kind": kind, "pivot_index": pivot_i, "pivot_date": bars[pivot_i].date,
                 "price": bars[pivot_i].close, "confirmed_index": i,
                 "confirmed_date": bars[i].date}
        pivots.append(pivot)
        if kind != "low" or len(pivots) < 3:
            continue
        a, b, d = pivots[-3:]
        if [a["kind"], b["kind"], d["kind"]] != ["low", "high", "low"]:
            continue
        impulse = b["price"] - a["price"]
        if impulse <= 0:
            continue
        retrace = (b["price"] - d["price"]) / impulse
        size = impulse / atr[b["pivot_index"]]
        trend_ok = bool(p > sma[i])
        reasons = []
        if not trend_ok:
            reasons.append("below_sma200")
        if size < cfg.min_impulse_atr:
            reasons.append("impulse_too_small")
        if retrace < cfg.retrace_min:
            reasons.append("pullback_too_shallow")
        if retrace > cfg.retrace_max:
            reasons.append("pullback_too_deep")
        candidate = not reasons
        signals.append({
            "signal_index": i, "signal_date": bars[i].date,
            "anchor_date": a["pivot_date"], "anchor_price": a["price"],
            "peak_date": b["pivot_date"], "peak_price": b["price"],
            "trough_date": d["pivot_date"], "trough_price": d["price"],
            "confirmation_delay_bars": i - d["pivot_index"],
            "signal_close": p, "atr": float(atr[i]), "retrace": retrace,
            "impulse_atr": size, "trend_ok": trend_ok, "candidate": bool(candidate),
            "rejected_by": ";".join(reasons),
            "stop": d["price"] - cfg.stop_buffer_atr * atr[i],
        })
    return pivots, signals, atr, sma


def net_return(entry, exit_price, cfg):
    cost = cfg.cost_bps / 10000
    return exit_price * (1 - cost) / (entry * (1 + cost)) - 1


def barrier_trade(bars, signal, cfg):
    """Secondary hypothetical trade, independent of primary fixed-horizon label."""
    t = signal["signal_index"]
    entry_i, last_i = t + 1, t + cfg.horizon
    entry, stop = bars[entry_i].open, signal["stop"]
    if entry <= stop or stop <= 0:
        return {"barrier_status": "skip_open_below_stop", "barrier_exit_date": "",
                "barrier_exit_price": "", "barrier_net": "", "target": ""}
    target = entry + cfg.target_r * (entry - stop)
    exit_i, price, reason = last_i, bars[last_i].close, "time"
    for j in range(entry_i, last_i + 1):
        b = bars[j]
        if b.open <= stop:
            exit_i, price, reason = j, b.open, "gap_stop"
        elif b.open >= target:
            # Conservative limit fill: do not award favorable opening gap.
            exit_i, price, reason = j, target, "gap_target"
        elif b.low <= stop:
            exit_i, price = j, stop
            reason = "both_hit_stop_first" if b.high >= target else "stop"
        elif b.high >= target:
            exit_i, price, reason = j, target, "target"
        else:
            continue
        break
    return {"barrier_status": reason, "barrier_exit_date": bars[exit_i].date,
            "barrier_exit_price": price, "barrier_net": net_return(entry, price, cfg),
            "target": target}


def select_events(bars, signals, cfg, start, end, candidates=True):
    events, available_after = [], -1
    for s in signals:
        t = s["signal_index"]
        if not s.get("trend_ok", True):
            continue
        if candidates and not s["candidate"]:
            continue
        if not start <= s["signal_date"] < end:
            continue
        if t + cfg.horizon >= len(bars) or bars[t + cfg.horizon].date >= end:
            continue  # right-censored, not assumed win/loss
        if t + 1 <= available_after:
            continue  # no overlapping holding windows, selected chronologically
        entry = bars[t + 1].open
        event = dict(s, entry_date=bars[t + 1].date, entry_price=entry,
                     exit_date=bars[t + cfg.horizon].date)
        for h in sorted(set((5, 10, cfg.horizon))):
            if h <= cfg.horizon:
                event[f"net_{h}d"] = net_return(entry, bars[t + h].close, cfg)
        event["primary_net"] = event[f"net_{cfg.horizon}d"]
        event.update(barrier_trade(bars, s, cfg))
        events.append(event)
        available_after = t + cfg.horizon
    return events


def quarter(d):
    dt = date.fromisoformat(d)
    return f"{dt.year}Q{(dt.month - 1) // 3 + 1}"


def vol_bin(atr, close):
    # Fixed bins; no quantiles estimated with future observations.
    return int(atr / close >= 0.02) + int(atr / close >= 0.04)


def matched_controls(bars, events, signals, atr, sma, cfg, start, end):
    """Retrospective comparison, not a trading strategy or causal estimator."""
    candidate_dates = {s["signal_index"] for s in signals if s["candidate"]}
    pools = {}
    for t, b in enumerate(bars):
        if not start <= b.date < end or t + cfg.horizon >= len(bars):
            continue
        if bars[t + cfg.horizon].date >= end or not b.close > sma[t] or t in candidate_dates:
            continue
        key = (quarter(b.date), vol_bin(atr[t], b.close))
        pools.setdefault(key, []).append(net_return(bars[t + 1].open, bars[t + cfg.horizon].close, cfg))
    for e in events:
        t = e["signal_index"]
        values = pools.get((quarter(e["signal_date"]), vol_bin(atr[t], bars[t].close)), [])
        e["control_n"] = len(values)
        e["control_mean"] = float(np.mean(values)) if values else None
        e["excess_vs_control"] = e["primary_net"] - e["control_mean"] if values else None


def cluster_interval(events, field, calendar_quarters, draws, seed):
    """Circular moving-block bootstrap over TWO adjacent calendar quarters.

    All events in a sampled quarter stay together; empty quarters are included.
    This is an exploratory dependence-aware interval, not a proof of causality.
    """
    groups = [[e[field] for e in events if quarter(e["signal_date"]) == q and e.get(field) is not None]
              for q in calendar_quarters]
    n = len(groups)
    populated = sum(bool(g) for g in groups)
    if populated < 4 or sum(map(len, groups)) < 8:
        return None
    rng, means = np.random.default_rng(seed), []
    for _ in range(draws):
        starts = rng.integers(0, n, size=math.ceil(n / 2))
        idx = [int((s + offset) % n) for s in starts for offset in (0, 1)][:n]
        values = [v for j in idx for v in groups[j]]
        if values:
            means.append(float(np.mean(values)))
    return [float(x) for x in np.quantile(means, [0.025, 0.975])] if means else None


def summarize(events, quarters, draws, seed):
    values = [e["primary_net"] for e in events]
    excess = [e["excess_vs_control"] for e in events if e["excess_vs_control"] is not None]
    ci = cluster_interval(events, "excess_vs_control", quarters, draws, seed)
    covered = len({quarter(e["signal_date"]) for e in events if e["excess_vs_control"] is not None})
    if len(excess) < 30 or covered < 8:
        verdict = "insufficient_sample"
    elif ci and ci[0] > 0:
        verdict = "positive_exploratory_evidence_only"
    else:
        verdict = "no_clear_incremental_evidence"
    return {"n": len(events), "matched_n": len(excess), "event_quarters": covered,
            "mean_net": float(np.mean(values)) if values else None,
            "median_net": float(np.median(values)) if values else None,
            "win_rate": float(np.mean(np.array(values) > 0)) if values else None,
            "mean_excess": float(np.mean(excess)) if excess else None,
            "excess_95ci": ci, "verdict": verdict}


def pct(x):
    return "N/A" if x is None else f"{x * 100:.2f}%"


def verify_prefixes(bars, cfg, pivots, signals):
    """Recompute from truncated real data, including just before/at each candidate."""
    cuts = set(int(x) for x in np.linspace(cfg.trend_days + 1, len(bars), 32))
    for s in signals:
        if s["candidate"]:
            cuts.update((s["signal_index"], s["signal_index"] + 1))
    for cut in sorted(cuts):
        pp, ss, _, _ = detect(bars[:cut], cfg)
        if pp != [v for v in pivots if v["confirmed_index"] < cut]:
            raise AssertionError(f"Pivot repainting detected at prefix {cut}")
        if ss != [v for v in signals if v["signal_index"] < cut]:
            raise AssertionError(f"Signal repainting detected at prefix {cut}")
    return len(cuts)


def plot_report(bars, signals, groups, out):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = [b for b in bars if "2024-01-01" <= b.date < "2026-01-01"]
    if not selected:
        return
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    ax = axes[0]
    ax.plot([date.fromisoformat(b.date) for b in selected], [b.close for b in selected],
            color="#34495e", lw=1.2, label="Adjusted close")
    focus = [s for s in signals if s["candidate"] and "2024-01-01" <= s["signal_date"] < "2026-01-01"]
    ax.scatter([date.fromisoformat(s["trough_date"]) for s in focus], [s["trough_price"] for s in focus],
               facecolors="none", edgecolors="#c0392b", label="Trough (only known later)", zorder=3)
    ax.scatter([date.fromisoformat(s["signal_date"]) for s in focus], [s["signal_close"] for s in focus],
               marker="^", color="#00876c", label="Confirmation at close", zorder=4)
    events = groups.get("focus_2024_2025", {}).get("candidate", [])
    ax.scatter([date.fromisoformat(e["entry_date"]) for e in events], [e["entry_price"] for e in events],
               marker="x", color="#8e44ad", label="Next-open entry (non-overlapping)", zorder=5)
    ax.set(title="NVDA pullback candidates: 2024-2025 | no hindsight entries", ylabel="Adjusted USD")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=.2)
    ax = axes[1]
    if events:
        x = np.arange(len(events))
        ax.bar(x - .18, [100 * e["primary_net"] for e in events], width=.36, label="Candidate net return")
        ax.bar(x + .18, [100 * e["control_mean"] if e["control_mean"] is not None else np.nan for e in events], width=.36,
               label="Matched control mean (missing omitted)")
        ax.set_xticks(x, [e["signal_date"] for e in events], rotation=45, ha="right")
    ax.axhline(0, color="black", lw=.7)
    ax.set(title="Fixed holding horizon; both sides include costs | individual events, not portfolio returns",
           ylabel="Return (%)")
    if events:
        ax.legend(fontsize=8)
    fig.savefig(out / "nvda_2024_2025.png", dpi=160)
    fig.savefig(out / "nvda_2024_2025.svg")
    plt.close(fig)


def report(summary, out):
    lines = ["NVDA 回撤结束候选点：事件研究", "=" * 60,
             "主检验：确认日收盘后产生信号，次日开盘入场，持有固定交易日数。",
             "历史选股/选区间存在事后选择：所有结果都是探索性证据，不是已证明的交易优势。",
             f"主参数：{json.dumps(summary['config'], ensure_ascii=False)}", ""]
    for name, arms in summary["periods"].items():
        lines.append(name)
        for arm, s in arms.items():
            ci = s["excess_95ci"]
            interval = f"[{pct(ci[0])}, {pct(ci[1])}]" if ci else "样本不足，不报告"
            lines.append(f"  {arm}: n={s['n']}, 胜率={pct(s['win_rate'])}, "
                         f"平均净收益={pct(s['mean_net'])}, 对照超额={pct(s['mean_excess'])}, "
                         f"超额95%区间={interval}, 判断={s['verdict']}")
        lines.append("")
    lines += ["判断说明：insufficient_sample=样本不足；no_clear_incremental_evidence=未发现明确增量证据；",
              "positive_exploratory_evidence_only=仅存在探索性正向证据，仍需前瞻验证。",
              "原始普通反弹信号包含候选信号；各组独立剔除重叠后并非严格子集，也非独立样本。",
              "匹配对照：同季度、相同预设ATR/价格分组、收盘价高于200日均线的非候选日期。",
              "置信区间按连续两个季度为块重采样；对照窗口允许重叠，少量季度的区间不稳定。",
              "逐年结果及5/10日收益属于次要探索，不据其调参或挑选最佳结果。",
              "均值是每次事件收益，不是年化收益或资金曲线；未计现金利息和税款。",
              "barrier_*为附加的结构止损/2R止盈模拟，不能替代主检验。"]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="2015-01-01", help="Download start, includes warm-up")
    p.add_argument("--end", default=date.today().isoformat(), help="Exclusive end; default today excludes incomplete session")
    p.add_argument("--csv", type=Path, help="Offline CSV: date,open,high,low,close,volume; consistently adjusted")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "nvda_v1")
    p.add_argument("--cache", type=Path, default=ROOT / "data")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--verify-causality", action="store_true", help="Check real-data prefix invariance")
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--cost-bps", type=float, default=10, help="Cost per side, default 10 bps")
    args = p.parse_args(argv)
    if args.start >= args.end or args.bootstrap < 100 or not 0 <= args.cost_bps < 10000:
        p.error("Require start < end, bootstrap >= 100 and 0 <= cost-bps < 10000")
    cfg = Config(cost_bps=args.cost_bps)
    if args.csv:
        bars = [b for b in read_csv(args.csv) if args.start <= b.date < args.end]
        source = {"source": "user-supplied adjusted CSV (adjustment not independently verified)",
                  "path": str(args.csv), "sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest()}
    else:
        bars, source = download("NVDA", args.start, args.end, args.cache, args.refresh)
    validate(bars)
    if len(bars) < cfg.trend_days + cfg.horizon + 1:
        raise ValueError("Not enough history: need at least 221 daily bars including warm-up")
    args.out.mkdir(parents=True, exist_ok=True)
    pivots, signals, atr, sma = detect(bars, cfg)
    periods = [("earlier_2016_2023", "2016-01-01", "2024-01-01"),
               ("focus_2024_2025", "2024-01-01", "2026-01-01"),
               ("later_2026", "2026-01-01", args.end)]
    years = sorted({b.date[:4] for b in bars if b.date >= "2016-01-01"})
    periods += [(y, f"{y}-01-01", f"{int(y) + 1}-01-01") for y in years]
    summary = {"version": VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(),
               "config": asdict(cfg), "source": source, "first_date": bars[0].date,
               "last_date": bars[-1].date, "bars": len(bars), "bootstrap_draws": args.bootstrap,
               "seed": args.seed, "python": platform.python_version(), "numpy": np.__version__,
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "periods": {}}
    if args.verify_causality:
        summary["causality_prefix_checks"] = verify_prefixes(bars, cfg, pivots, signals)
        print(f"Causality prefix checks passed: {summary['causality_prefix_checks']}")
    groups = {}
    for name, start, end in periods:
        end = min(end, args.end)
        quarters = sorted({quarter(b.date) for b in bars if start <= b.date < end})
        if not quarters:
            continue
        arms = {}
        groups[name] = {}
        for arm, candidate in (("candidate", True), ("generic_rebound", False)):
            events = select_events(bars, signals, cfg, start, end, candidate)
            matched_controls(bars, events, signals, atr, sma, cfg, start, end)
            arms[arm] = summarize(events, quarters, args.bootstrap, args.seed)
            groups[name][arm] = events
            write_csv(args.out / f"events_{name}_{arm}.csv", events)
        summary["periods"][name] = arms
    write_csv(args.out / "prices.csv", (asdict(b) for b in bars))
    write_csv(args.out / "pivots.csv", pivots)
    write_csv(args.out / "signals.csv", signals)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    report(summary, args.out)
    if not args.no_plot:
        plot_report(bars, signals, groups, args.out)
    return summary


if __name__ == "__main__":
    try:
        main()
    except (ValueError, requests.RequestException, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
