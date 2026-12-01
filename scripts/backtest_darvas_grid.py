"""다바스 상승 박스 레인지 전략 그리드 백테스트.

backtest_darvas_range.py 의 진입 규칙(상승 박스 하단 + 반등 양봉)을 고정하고
아래 세 축을 탐색한다.
  1. 손절: 하드(하단 × 0.97 장중) / 종가 < 하단 − 1.0 ATR / 종가 < 하단 − 1.5 ATR
  2. 종목 추세 필터: 없음 / 신호일 종가 > MA60 / 종가 > MA120
  3. 유니버스: 3종목 / 코스피 시총 상위 20 (현재 기준 → 생존편향 있음)

실행: python scripts/backtest_darvas_grid.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from itertools import product
from typing import Optional

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import backtest_darvas_range as base  # noqa: E402  (django.setup 포함)
from dolpha.darvas import Box, detect_boxes  # noqa: E402
from myweb.models import StockAnalysis  # noqa: E402

TREND_FILTER = {"up"}
MIN_WIDTHS = [5.0, 8.0]
STOP_MODES = {"하드3%": None, "ATR1.0": 1.0, "ATR1.5": 1.5}
MA_FILTERS = {"없음": None, "MA60": 60, "MA120": 120}
TOP_N = 20


@dataclass(frozen=True)
class Params:
    stop_atr: Optional[float]
    ma_period: Optional[int]
    min_width: float


def moving_average(closes: list[float], period: int) -> list[Optional[float]]:
    out: list[Optional[float]] = []
    total = 0.0
    for i, c in enumerate(closes):
        total += c
        if i >= period:
            total -= closes[i - period]
        out.append(total / period if i + 1 >= period else None)
    return out


def simulate(bars: list[dict], atr: list, box: Box, entry_idx: int, code: str, p: Params) -> Optional[base.Trade]:
    entry = bars[entry_idx]["open"]
    mid, tp2 = box.mid, box.top * base.TP2_RATIO
    atr_val = atr[entry_idx - 1] or 0
    hard_stop = box.bottom * base.HARD_STOP_RATIO if p.stop_atr is None else None
    close_stop = box.bottom - atr_val * (p.stop_atr if p.stop_atr is not None else 1.0)
    if entry >= mid or (hard_stop is not None and entry <= hard_stop) or entry <= close_stop:
        return None

    remaining, realized, reason, pending_exit = 1.0, 0.0, "데이터끝", False
    last = entry_idx
    for k in range(entry_idx, min(len(bars), entry_idx + base.MAX_HOLD_DAYS)):
        b, last = bars[k], k
        if pending_exit:
            realized += remaining * (b["open"] / entry - 1)
            remaining, reason = 0.0, "종가손절"
            break
        if hard_stop is not None and b["low"] <= hard_stop:
            realized += remaining * (min(b["open"], hard_stop) / entry - 1)
            remaining, reason = 0.0, "하드손절"
            break
        if remaining == 1.0 and b["high"] >= mid:
            realized += base.TP1_WEIGHT * (max(b["open"], mid) / entry - 1)
            remaining -= base.TP1_WEIGHT
            reason = "1차익절"
        if b["high"] >= tp2:
            realized += remaining * (max(b["open"], tp2) / entry - 1)
            remaining, reason = 0.0, "2차익절"
            break
        if b["close"] < close_stop:
            pending_exit = True
    if remaining > 0:
        realized += remaining * (bars[last]["close"] / entry - 1)
        reason = "시간청산"
    return base.Trade(
        code=code,
        entry_date=bars[entry_idx]["date"].isoformat(),
        exit_date=bars[last]["date"].isoformat(),
        trend=box.trend,
        width_pct=round(box.height_pct, 1),
        ret_pct=realized * 100 - base.COST_ROUNDTRIP_PCT,
        reason=reason,
        hold_days=last - entry_idx + 1,
    )


def run_stock(code: str, prepared: dict, p: Params) -> list[base.Trade]:
    bars, atr, boxes = prepared["bars"], prepared["atr"], prepared["boxes"]
    ma = prepared["ma"].get(p.ma_period)
    trades: list[base.Trade] = []
    busy_until = -1
    for box in boxes:
        if box.trend not in TREND_FILTER or not (p.min_width <= box.height_pct <= base.MAX_WIDTH_PCT):
            continue
        for t in range(max(box.confirm_idx, busy_until + 1), box.end_idx):
            if t + 1 >= len(bars) or not base.is_signal(bars[t], box):
                continue
            if ma is not None and (ma[t] is None or bars[t]["close"] <= ma[t]):
                continue
            trade = simulate(bars, atr, box, t + 1, code, p)
            if trade is None:
                continue
            trades.append(trade)
            busy_until = t + trade.hold_days
            break
    return trades


def prepare(bars: list[dict]) -> dict:
    closes = [b["close"] for b in bars]
    return {
        "bars": bars,
        "atr": base.calc_atr(bars),
        "boxes": detect_boxes([b["high"] for b in bars], [b["low"] for b in bars], closes),
        "ma": {n: moving_average(closes, n) for n in MA_FILTERS.values() if n},
    }


def top_codes(n: int) -> list[tuple[str, str]]:
    latest = StockAnalysis.objects.latest("date").date
    return list(
        StockAnalysis.objects.filter(date=latest, code__market="KOSPI", market_cap__isnull=False)
        .order_by("-market_cap")
        .values_list("code_id", "code__name")[:n]
    )


def main() -> None:
    universe = top_codes(TOP_N)
    names = dict(universe)
    prepared = {}
    for code, _ in universe:
        bars = base.load_bars_fdr(code)
        if len(bars) > 200:
            prepared[code] = prepare(bars)
    print(f"유니버스 {len(prepared)}종목 로드 완료\n")

    groups = {"3종목": base.CODES, f"상위{TOP_N}": list(prepared)}
    results = []
    for (gname, codes), (sname, stop), (mname, ma), width in product(
        groups.items(), STOP_MODES.items(), MA_FILTERS.items(), MIN_WIDTHS
    ):
        p = Params(stop, ma, width)
        trades = [t for c in codes if c in prepared for t in run_stock(c, prepared[c], p)]
        s = base.summarize(trades)
        results.append((gname, sname, mname, width, s, trades))
        print(f"[{gname:5s} 손절 {sname:6s} 추세 {mname:5s} 폭≥{width:.0f}%] {base.fmt(s)}")

    best = max(
        (r for r in results if r[0] != "3종목" and r[4]["n"] >= 30),
        key=lambda r: r[4]["pf"],
        default=None,
    )
    if not best:
        return
    gname, sname, mname, width, s, trades = best
    print(f"\n=== 상위{TOP_N} 최고 PF: 손절 {sname} / 추세 {mname} / 폭≥{width:.0f}% ===")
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
