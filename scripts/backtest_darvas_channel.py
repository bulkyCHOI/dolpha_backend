"""기울어진 평행 채널 레인지 전략 그리드 백테스트.

수평 박스 대신 dolpha.darvas.detect_channels 의 평행 채널을 쓴다.
- 신호(t 종가): 그날까지의 데이터로 다시 맞춘 채널(fit_channel(start, t)) 기준
  close <= 하단선 + 25% 채널폭, 양봉, 종가가 당일 봉 상단 50% 이상.
- 진입: t+1 시가. 진입 시점 채널 직선을 고정하고, 이후 날짜로 연장해 쓴다.
- 청산(k일): 1차 50% 중심선(k), 2차 잔량 상단선(k) × 0.98,
  손절 종가 < 하단선(k) − ATR × 배수 → 다음 날 시가, 20거래일 시간청산.
- 비용 왕복 0.5%.

실행: python scripts/backtest_darvas_channel.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from itertools import product
from typing import Optional

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import backtest_darvas_grid as grid  # noqa: E402  (django.setup 포함)
from dolpha.darvas import ChannelFit, detect_channels, fit_channel  # noqa: E402
from dolpha.darvas.channel_detector import classify_slope  # noqa: E402

base = grid.base

TREND_SETS = {"상승": {"up"}, "상승+횡보": {"up", "sideways"}, "전체": {"up", "sideways", "down"}}
STOP_ATRS = [1.0, 1.5]
MA_FILTERS = {"없음": None, "MA120": 120}
MIN_WIDTH_PCT = 8.0
ENTRY_ZONE_RATIO = 0.25


@dataclass(frozen=True)
class Params:
    trends: frozenset
    stop_atr: float
    ma_period: Optional[int]


@dataclass(frozen=True)
class ChannelTrade:
    code: str
    entry_date: str
    exit_date: str
    trend: str
    ret_pct: float
    reason: str
    hold_days: int
    entry_price: float
    exit_price: float


def is_signal(bar: dict, fit: ChannelFit, t: int) -> bool:
    lower, upper = fit.lower_at(t), fit.upper_at(t)
    in_zone = lower <= bar["close"] <= lower + (upper - lower) * ENTRY_ZONE_RATIO
    bullish = bar["close"] > bar["open"]
    upper_half = bar["close"] >= (bar["high"] + bar["low"]) / 2
    return in_zone and bullish and upper_half


def simulate(bars: list[dict], atr: list, fit: ChannelFit, trend: str, i0: int, code: str, p: Params):
    entry = bars[i0]["open"]
    atr_val = atr[i0 - 1] or 0
    if entry >= fit.mid_at(i0) or entry <= fit.lower_at(i0) - atr_val * p.stop_atr:
        return None

    remaining, realized, reason, pending = 1.0, 0.0, "시간청산", False
    last, exit_px = i0, entry
    for k in range(i0, min(len(bars), i0 + base.MAX_HOLD_DAYS)):
        b, last = bars[k], k
        if pending:
            realized += remaining * (b["open"] / entry - 1)
            remaining, reason, exit_px = 0.0, "종가손절", b["open"]
            break
        mid, tp2 = fit.mid_at(k), fit.upper_at(k) * base.TP2_RATIO
        if remaining == 1.0 and b["high"] >= mid:
            realized += base.TP1_WEIGHT * (max(b["open"], mid) / entry - 1)
            remaining -= base.TP1_WEIGHT
        if b["high"] >= tp2:
            exit_px = max(b["open"], tp2)
            realized += remaining * (exit_px / entry - 1)
            remaining, reason = 0.0, "2차익절"
            break
        if b["close"] < fit.lower_at(k) - atr_val * p.stop_atr:
            pending = True
    if remaining > 0:
        exit_px = bars[last]["close"]
        realized += remaining * (exit_px / entry - 1)
    return ChannelTrade(
        code, bars[i0]["date"].isoformat(), bars[last]["date"].isoformat(), trend,
        realized * 100 - base.COST_ROUNDTRIP_PCT, reason, last - i0 + 1, entry, exit_px,
    )


def prepare(bars: list[dict]) -> dict:
    highs, lows, closes = ([b[k] for b in bars] for k in ("high", "low", "close"))
    return {
        "bars": bars, "highs": highs, "lows": lows, "closes": closes,
        "atr": base.calc_atr(bars),
        "channels": detect_channels(highs, lows, closes),
        "ma": {120: grid.moving_average(closes, 120)},
    }


def run_stock(code: str, d: dict, p: Params) -> list[ChannelTrade]:
    bars, atr = d["bars"], d["atr"]
    ma = d["ma"].get(p.ma_period)
    trades: list[ChannelTrade] = []
    busy_until = -1
    for ch in d["channels"]:
        for t in range(max(ch.confirm_idx, busy_until + 1), ch.end_idx):
            if t + 1 >= len(bars):
                break
            fit = fit_channel(d["highs"], d["lows"], d["closes"], ch.start_idx, t)
            trend = classify_slope(fit.slope_pct_at(t))
            if trend not in p.trends or fit.width_pct_at(t) < MIN_WIDTH_PCT:
                continue
            if ma is not None and (ma[t] is None or bars[t]["close"] <= ma[t]):
                continue
            if not is_signal(bars[t], fit, t):
                continue
            trade = simulate(bars, atr, fit, trend, t + 1, code, p)
            if trade is None:
                continue
            trades.append(trade)
            busy_until = t + trade.hold_days
            break
    return trades


def main() -> None:
    universe = grid.top_codes(grid.TOP_N)
    names = dict(universe)
    data = {}
    for code, _ in universe:
        bars = base.load_bars_fdr(code)
        if len(bars) > 200:
            data[code] = prepare(bars)
    groups = {"3종목": base.CODES, f"상위{grid.TOP_N}": list(data)}

    results = []
    for (gname, codes), (tname, trends), stop, (mname, ma) in product(
        groups.items(), TREND_SETS.items(), STOP_ATRS, MA_FILTERS.items()
    ):
        p = Params(frozenset(trends), stop, ma)
        trades = [t for c in codes for t in run_stock(c, data[c], p)]
        s = base.summarize(trades)
        results.append((gname, tname, stop, mname, s, trades))
        print(f"[{gname:5s} {tname:6s} ATR{stop} {mname:5s}] {base.fmt(s)}")

    best = max((r for r in results if r[0] != "3종목" and r[4]["n"] >= 30), key=lambda r: r[4]["pf"], default=None)
    if not best:
        return
    gname, tname, stop, mname, s, trades = best
    print(f"\n=== 상위{grid.TOP_N} 최고 PF: {tname} / ATR{stop} / {mname} ===")
    by_code: dict[str, list] = {}
    for t in trades:
        by_code.setdefault(t.code, []).append(t)
    for code, ts in sorted(by_code.items(), key=lambda kv: -sum(t.ret_pct for t in kv[1])):
        print(f"  {names.get(code, code):10s} {base.fmt(base.summarize(ts))}")
    print("연도별")
    for year in sorted({t.entry_date[:4] for t in trades}):
        print(f"  {year} {base.fmt(base.summarize([t for t in trades if t.entry_date.startswith(year)]))}")
    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.reason] = reasons.get(t.reason, 0) + 1
    print(f"청산사유 {reasons}")


if __name__ == "__main__":
    main()
