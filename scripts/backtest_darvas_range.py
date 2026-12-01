"""다바스 박스 레인지(하단 매수 → 상단 매도) 일봉 백테스트.

규칙 (docs 설계안 기준):
- 박스: dolpha.darvas.detect_boxes. 하단 확정 봉(confirm_idx) 종가부터 박스를 안다고 본다.
- 신호(t 종가): close <= bottom + min(25% 박스폭, 3% × bottom), 양봉, 종가가 당일 봉 상단 50% 이상.
- 진입: t+1 시가. 시가가 이미 박스 중간 이상이거나 하드 손절선 아래면 건너뜀.
- 청산(진입 시점 박스 레벨 고정):
    1차 50%  박스 중간값
    2차 잔량  상단 × 0.98
    하드 손절 장중 하단 × 0.97
    종가 손절 종가 < 하단 − ATR20 → 다음 날 시가
    시간 청산 20거래일 종가
  같은 봉에서 손절·익절이 겹치면 손절을 먼저 적용(보수적).
- 비용: 왕복 0.5% (수수료·거래세·슬리피지).

실행: python scripts/backtest_darvas_range.py          # DB 일봉
      python scripts/backtest_darvas_range.py --fdr    # FinanceDataReader 2010~ (DB 미저장)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from itertools import product
from typing import Optional

import django

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "dolpha.settings")
django.setup()

from dolpha.darvas import Box, detect_boxes  # noqa: E402
from myweb.models import Company, StockOHLCV  # noqa: E402

CODES = ["005930", "000660", "005380"]

COST_ROUNDTRIP_PCT = 0.5
ATR_PERIOD = 20
ENTRY_ZONE_WIDTH_RATIO = 0.25
ENTRY_ZONE_MAX_PCT = 3.0
TP1_WEIGHT = 0.5
TP2_RATIO = 0.98
HARD_STOP_RATIO = 0.97
MAX_HOLD_DAYS = 20
MAX_WIDTH_PCT = 25.0

# 그리드: (추세 필터, 최소 박스 폭 %)
TREND_FILTERS = {"전체": None, "횡보만": {"sideways"}, "횡보+상승": {"sideways", "up"}}
MIN_WIDTHS = [2.0, 5.0, 8.0]


@dataclass(frozen=True)
class Trade:
    code: str
    entry_date: str
    exit_date: str
    trend: str
    width_pct: float
    ret_pct: float
    reason: str
    hold_days: int


def load_bars(code: str) -> list[dict]:
    return list(
        StockOHLCV.objects.filter(code_id=code, open__gt=0)
        .order_by("date")
        .values("date", "open", "high", "low", "close")
    )


FDR_START = "2010-01-01"


def load_bars_fdr(code: str) -> list[dict]:
    import FinanceDataReader as fdr

    df = fdr.DataReader(code, FDR_START)
    df = df[df["Open"] > 0]
    return [
        {"date": idx.date(), "open": float(r.Open), "high": float(r.High), "low": float(r.Low), "close": float(r.Close)}
        for idx, r in df.iterrows()
    ]


def calc_atr(bars: list[dict], period: int = ATR_PERIOD) -> list[Optional[float]]:
    trs = []
    for i, b in enumerate(bars):
        prev_close = bars[i - 1]["close"] if i else b["close"]
        trs.append(max(b["high"] - b["low"], abs(b["high"] - prev_close), abs(b["low"] - prev_close)))
    return [None if i + 1 < period else sum(trs[i + 1 - period : i + 1]) / period for i in range(len(trs))]


def is_signal(bar: dict, box: Box) -> bool:
    zone = min((box.top - box.bottom) * ENTRY_ZONE_WIDTH_RATIO, box.bottom * ENTRY_ZONE_MAX_PCT / 100)
    in_zone = box.bottom <= bar["close"] <= box.bottom + zone
    bullish = bar["close"] > bar["open"]
    upper_half = bar["close"] >= (bar["high"] + bar["low"]) / 2
    return in_zone and bullish and upper_half


def simulate(bars: list[dict], atr: list, box: Box, entry_idx: int, code: str) -> Optional[Trade]:
    entry = bars[entry_idx]["open"]
    mid = box.mid
    tp2 = box.top * TP2_RATIO
    hard_stop = box.bottom * HARD_STOP_RATIO
    if entry >= mid or entry <= hard_stop:
        return None
    close_stop = box.bottom - (atr[entry_idx - 1] or 0)

    remaining, realized, reason = 1.0, 0.0, "데이터끝"
    pending_exit = False
    last = entry_idx
    for k in range(entry_idx, min(len(bars), entry_idx + MAX_HOLD_DAYS)):
        b, last = bars[k], k
        if pending_exit:
            realized += remaining * (b["open"] / entry - 1)
            remaining, reason = 0.0, "종가손절"
            break
        if b["low"] <= hard_stop:
            realized += remaining * (min(b["open"], hard_stop) / entry - 1)
            remaining, reason = 0.0, "하드손절"
            break
        if remaining == 1.0 and b["high"] >= mid:
            realized += TP1_WEIGHT * (max(b["open"], mid) / entry - 1)
            remaining -= TP1_WEIGHT
            reason = "1차익절"
        if b["high"] >= tp2:
            realized += remaining * (max(b["open"], tp2) / entry - 1)
            remaining, reason = 0.0, "2차익절"
            break
        if b["close"] < close_stop:
            pending_exit = True
    if remaining > 0:
        realized += remaining * (bars[last]["close"] / entry - 1)
        reason = "시간청산" if reason in ("1차익절", "데이터끝") and last - entry_idx + 1 >= MAX_HOLD_DAYS else reason
    return Trade(
        code=code,
        entry_date=bars[entry_idx]["date"].isoformat(),
        exit_date=bars[last]["date"].isoformat(),
        trend=box.trend,
        width_pct=round(box.height_pct, 1),
        ret_pct=realized * 100 - COST_ROUNDTRIP_PCT,
        reason=reason,
        hold_days=last - entry_idx + 1,
    )


def run_stock(code: str, bars: list[dict], trends: Optional[set], min_width: float) -> list[Trade]:
    atr = calc_atr(bars)
    boxes = detect_boxes([b["high"] for b in bars], [b["low"] for b in bars], [b["close"] for b in bars])
    trades: list[Trade] = []
    busy_until = -1
    for box in boxes:
        if trends and box.trend not in trends:
            continue
        if not (min_width <= box.height_pct <= MAX_WIDTH_PCT):
            continue
        # t 종가가 박스 안에 있어야 하므로 이탈 봉(end_idx)은 제외
        for t in range(max(box.confirm_idx, busy_until + 1), box.end_idx):
            if t + 1 >= len(bars) or not is_signal(bars[t], box):
                continue
            trade = simulate(bars, atr, box, t + 1, code)
            if trade is None:
                continue
            trades.append(trade)
            busy_until = t + trade.hold_days
            break  # 한 박스당 1회 진입 후 다음 박스로 (재진입은 busy_until 이후 다음 박스에서)
    return trades


def summarize(trades: list[Trade]) -> dict:
    if not trades:
        return {"n": 0}
    rets = [t.ret_pct for t in trades]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    equity, peak, mdd = 1.0, 1.0, 0.0
    for r in rets:
        equity *= 1 + r / 100
        peak = max(peak, equity)
        mdd = min(mdd, equity / peak - 1)
    return {
        "n": len(rets),
        "win": len(wins) / len(rets) * 100,
        "avg": sum(rets) / len(rets),
        "pf": sum(wins) / abs(sum(losses)) if losses and sum(losses) else float("inf"),
        "cum": (equity - 1) * 100,
        "mdd": mdd * 100,
        "hold": sum(t.hold_days for t in trades) / len(trades),
    }


def fmt(s: dict) -> str:
    if s["n"] == 0:
        return "거래 없음"
    return (
        f"n={s['n']:3d}  승률 {s['win']:5.1f}%  평균 {s['avg']:+5.2f}%  PF {s['pf']:4.2f}  "
        f"누적 {s['cum']:+7.1f}%  MDD {s['mdd']:6.1f}%  보유 {s['hold']:4.1f}일"
    )


def main() -> None:
    loader = load_bars_fdr if "--fdr" in sys.argv else load_bars
    data = {c: loader(c) for c in CODES}
    names = dict(Company.objects.filter(code__in=CODES).values_list("code", "name"))
    for c, bars in data.items():
        bh = (bars[-1]["close"] / bars[0]["close"] - 1) * 100
        print(f"{names.get(c, c)}({c}) {bars[0]['date']} ~ {bars[-1]['date']}  {len(bars)}봉  바이앤홀드 {bh:+.0f}%")

    print("\n=== 그리드 (3종목 합산) ===")
    for (label, trends), min_w in product(TREND_FILTERS.items(), MIN_WIDTHS):
        trades = [t for c in CODES for t in run_stock(c, data[c], trends, min_w)]
        print(f"[{label:6s} 폭≥{min_w:3.0f}%] {fmt(summarize(trades))}")

    print("\n=== 종목별 / 기본안(횡보만, 폭≥8%) & (전체, 폭≥5%) ===")
    for label, trends, min_w in [("횡보만 8%", {"sideways"}, 8.0), ("전체 5%", None, 5.0)]:
        for c in CODES:
            trades = run_stock(c, data[c], trends, min_w)
            print(f"[{label}] {names.get(c, c):8s} {fmt(summarize(trades))}")
            reasons: dict[str, int] = {}
            for t in trades:
                reasons[t.reason] = reasons.get(t.reason, 0) + 1
            print(f"           청산사유 {reasons}")

    print("\n=== 연도별 (전체, 폭≥5%, 3종목) ===")
    trades = [t for c in CODES for t in run_stock(c, data[c], None, 5.0)]
    for year in sorted({t.entry_date[:4] for t in trades}):
        print(f"{year} {fmt(summarize([t for t in trades if t.entry_date.startswith(year)]))}")


if __name__ == "__main__":
    main()
