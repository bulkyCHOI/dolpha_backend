"""다바스 ETF(모멘텀 상위 20 + 박스 분할매매) 일봉 백테스트.

DB·Django·KIS를 쓰지 않는다. FDR 일봉을 CSV로 캐시해 읽는다.

규칙 (dolpha.darvas_etf 기본 설정):
- 매주 마지막 거래일 종가로 유니버스 필터 → 모멘텀 순위, 다음 거래일부터 적용.
  신규 편입 상위 20, 보유 중이면 30위까지 유지, 30위 밖 4주 지나면 다음 시가 청산.
- 박스: detect_boxes, 전일 종가 기준 확정·진행 중이고 폭 3~20%, 횡보/상승 박스만.
- 매수 4분할(박스 25/10/0/-2% 위치, 각 25%): 저가 ≤ 분할가면 min(시가, 분할가) 체결.
- 매도 2분할(박스 50/95% 위치): 고가 ≥ 분할가면 max(시가, 분할가) 체결. 매수한 봉에서는 매도하지 않음.
- 손절: 장중 하단 −6% / 종가 하단 −3% 아래 → 다음 시가. 상단 돌파 후 상단 −2% 종가 이탈, 60거래일 시간 청산.
- 종목 예산 = 라운드 시작 시 평가금액 / 10, 동시 10종목. 비용 편도 0.15%.

비교군: KODEX 200 보유 / 모멘텀 상위 20 동일가중 주간 리밸런스 / 기존 다바스 규칙 근사(1매수·2매도·하드손절 3%·20일).

한계: 현재 상장 ETF만 받으므로 상장폐지 ETF가 빠진 생존 편향이 있고, 괴리율(NAV) 필터는 과거 NAV가 없어 적용하지 않는다.

실행: python scripts/backtest_darvas_etf.py [--cache /tmp/darvas_etf_cache] [--fetch] [--start 2019-01-01]
"""

from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import os
import sys
from dataclasses import dataclass, field, replace
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dolpha.darvas import detect_boxes  # noqa: E402
from dolpha.darvas_etf import legs as L  # noqa: E402
from dolpha.darvas_etf.levels import active_box_after, box_key  # noqa: E402
from dolpha.darvas_etf.momentum import momentum_score  # noqa: E402
from dolpha.darvas_etf.settings_schema import (  # noqa: E402
    MOMENTUM_12_1, MOMENTUM_VOL_ADJUSTED, DarvasEtfSettings, Leg, MomentumSettings, StopSettings,
)
from dolpha.darvas_etf.universe import (  # noqa: E402
    EtfCandidate, filter_universe, rank_scores, select_targets,
)
from dolpha.etf.classify import classify  # noqa: E402

BENCHMARK = "069500"
COST_PER_SIDE = 0.0015
INITIAL = 1.0
DATA_START = "2018-01-01"


# ── 데이터 ─────────────────────────────────────────────────────

@dataclass
class Series:
    code: str
    name: str
    dates: list
    o: list
    h: list
    l: list
    c: list
    v: list
    idx: dict = field(default_factory=dict)
    boxes: list = field(default_factory=list)
    cls: object = None


def fetch(cache: str) -> None:
    import FinanceDataReader as fdr

    os.makedirs(cache, exist_ok=True)
    listing = fdr.StockListing("ETF/KR")
    listing.to_csv(f"{cache}/listing.csv", index=False)
    for code in (str(c).zfill(6) for c in listing.Symbol):
        path = f"{cache}/{code}.csv"
        if not os.path.exists(path):
            fdr.DataReader(code, DATA_START).to_csv(path)


def load(cache: str) -> dict[str, Series]:
    out = {}
    with open(f"{cache}/listing.csv", encoding="utf-8") as f:
        listing = list(csv.DictReader(f))
    for row in listing:
        code = row["Symbol"].zfill(6)
        path = f"{cache}/{code}.csv"
        if not os.path.exists(path):
            continue
        s = Series(code, row["Name"], [], [], [], [], [], [])
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                close = float(r["Close"] or 0)
                if close <= 0:
                    continue
                s.dates.append(dt.date.fromisoformat(r["Date"][:10]))
                s.o.append(float(r["Open"]) or close)
                s.h.append(float(r["High"]) or close)
                s.l.append(float(r["Low"]) or close)
                s.c.append(close)
                s.v.append(float(r["Volume"]))
        if len(s.c) < 30:
            continue
        s.idx = {d: i for i, d in enumerate(s.dates)}
        s.boxes = detect_boxes(s.h, s.l, s.c)
        s.cls = classify(s.name, int(row["Category"]) if row["Category"] else None)
        out[code] = s
    return out


def week_ends(dates: list) -> set:
    ends = set()
    for a, b in zip(dates, dates[1:]):
        if a.isocalendar()[:2] != b.isocalendar()[:2]:
            ends.add(a)
    return ends


_RANK_CACHE: dict = {}


def ranking(data: dict[str, Series], day, cfg: DarvasEtfSettings, held: set) -> tuple[set, list]:
    key = (cfg.momentum, cfg.universe, day)
    if key not in _RANK_CACHE:
        _RANK_CACHE[key] = _rank(data, day, cfg)
    ranked = _RANK_CACHE[key]
    return select_targets(ranked, held, cfg.top_n, cfg.hold_rank_limit), ranked


def _rank(data: dict[str, Series], day, cfg: DarvasEtfSettings) -> list:
    cands = []
    for code, s in data.items():
        i = s.idx.get(day)
        if i is None:
            continue
        lo = max(0, i - 19)
        value = sum(s.c[k] * s.v[k] for k in range(lo, i + 1)) / (i + 1 - lo)
        cands.append(EtfCandidate(code, s.name, s.cls.underlying_key, s.cls.is_leverage,
                                  s.cls.is_inverse, s.cls.is_bond, i + 1, value, None))
    eligible = filter_universe(cands, cfg.universe)
    return rank_scores({
        c.code: momentum_score(data[c.code].c[: data[c.code].idx[day] + 1], cfg.momentum)
        for c in eligible
    })


# ── 전략 시뮬레이션 ────────────────────────────────────────────

@dataclass
class TradeLog:
    code: str
    days: int
    pnl: float
    reason: str


def simulate(data: dict[str, Series], calendar: list, cfg: DarvasEtfSettings) -> dict:
    ends = week_ends(calendar)
    cash, equity_curve = INITIAL, []
    rounds: dict[str, L.Round] = {}
    budgets: dict[str, float] = {}
    pnl_cash: dict[str, float] = {}      # 라운드별 현금 흐름(매도 − 매수)
    last_exit: dict[str, tuple] = {}     # code → (box_key, 사유, 청산 날짜 index)
    pending_exit: dict[str, str] = {}
    out_weeks: dict[str, int] = {}
    targets: set = set()
    trades: list[TradeLog] = []
    invested_sum = 0.0

    def close_round(code, price, reason, t):
        nonlocal cash
        r = rounds.pop(code)
        proceeds = r.qty * price * (1 - COST_PER_SIDE)
        cash += proceeds
        pnl = pnl_cash.pop(code) + proceeds
        trades.append(TradeLog(code, t - r.first_idx, pnl, reason))
        last_exit[code] = (r.box_key, reason, t)
        budgets.pop(code, None)
        pending_exit.pop(code, None)

    for t, day in enumerate(calendar):
        for code in sorted(rounds) + sorted(c for c in targets if c not in rounds):
            s = data[code]
            i = s.idx.get(day)
            if i is None or i == 0:
                continue
            o, h, lo, c = s.o[i], s.h[i], s.l[i], s.c[i]
            r = rounds.get(code)
            if r and code in pending_exit:
                close_round(code, o, pending_exit.pop(code), t)
                continue
            if r and lo <= L.intraday_stop_price(r, cfg):
                close_round(code, min(o, L.intraday_stop_price(r, cfg)), L.EXIT_STOP_INTRADAY, t)
                continue
            bought = False
            box = active_box_after(s.boxes, i - 1, cfg.box) if code in targets else None
            if box is not None:
                key = box_key(box)
                if r is None and _can_start(code, key, last_exit, t, cfg) and \
                        len(rounds) < cfg.max_concurrent_symbols:
                    r = L.new_round(key, box.top, box.bottom, t)
                    equity = cash + _holdings_value(rounds, data, day)
                    budgets[code] = equity / cfg.max_concurrent_symbols
                if r is not None and r.box_key == key:
                    for leg_no, price in L.buy_targets(r, cfg):
                        amount = budgets[code] * cfg.buy_legs[leg_no].weight
                        if lo > price or cash < amount:
                            continue
                        r, _ = L.apply_buy(r, leg_no, min(o, price), budgets[code], cfg, COST_PER_SIDE)
                        cash -= amount
                        pnl_cash[code] = pnl_cash.get(code, 0.0) - amount
                        bought = True
            if r is None or not r.is_open:
                continue
            rounds[code] = r
            if not bought:
                for leg_no, price in L.sell_targets(r, cfg):
                    if h < price:
                        continue
                    fill = max(o, price)
                    r, f = L.apply_sell(r, leg_no, fill, cfg)
                    proceeds = f.qty * fill * (1 - COST_PER_SIDE)
                    cash += proceeds
                    pnl_cash[code] += proceeds
                rounds[code] = r
                if not r.is_open:
                    rounds[code] = replace(r, qty=0.0)
                    close_round(code, fill, "take_profit", t)
                    continue
            r = L.mark_breakout(r, c)
            rounds[code] = r
            reason = L.close_exit_reason(r, c, t, cfg)
            if reason:
                pending_exit[code] = reason

        if day in ends:
            held = set(rounds)
            targets, _ = ranking(data, day, cfg, held | targets)
            for code in held:
                out_weeks[code] = 0 if code in targets else out_weeks.get(code, 0) + 1
                if out_weeks[code] > cfg.out_of_rank_max_weeks:
                    pending_exit.setdefault(code, L.EXIT_RANK)
        value = _holdings_value(rounds, data, day)
        invested_sum += value / (cash + value)
        equity_curve.append(cash + value)
    return _metrics(equity_curve, calendar, trades, invested_sum / len(calendar))


def _can_start(code, key, last_exit, t, cfg) -> bool:
    prev = last_exit.get(code)
    if prev is None or prev[0] != key:
        return True
    _, reason, when = prev
    if reason in (L.EXIT_STOP_CLOSE, L.EXIT_STOP_INTRADAY) or not cfg.reentry_same_box:
        return False
    return t - when >= cfg.reentry_cooldown_days


def _last_close(s: Series, day) -> Optional[float]:
    i = s.idx.get(day)
    if i is not None:
        return s.c[i]
    k = bisect.bisect_right(s.dates, day) - 1
    return s.c[k] if k >= 0 else None


def _holdings_value(rounds, data, day) -> float:
    return sum(r.qty * (_last_close(data[code], day) or 0) for code, r in rounds.items())


# ── 비교군 ────────────────────────────────────────────────────

def buy_and_hold(s: Series, calendar: list) -> dict:
    base = s.c[s.idx[calendar[0]]]
    curve = [_last_close(s, d) / base for d in calendar]
    return _metrics(curve, calendar, [], 1.0)


def momentum_hold(data, calendar, cfg: DarvasEtfSettings) -> dict:
    ends = week_ends(calendar)
    equity, weights, curve = INITIAL, {}, []
    prev_close: dict = {}
    for day in calendar:
        grown = {}
        for code, w in weights.items():
            c = _last_close(data[code], day)
            grown[code] = w * c / prev_close[code]
            prev_close[code] = c
        if grown:
            growth = sum(grown.values())
            equity *= growth
            weights = {k: v / growth for k, v in grown.items()}
        if day in ends:
            _, ranked = ranking(data, day, cfg, set())
            top = [r.code for r in ranked[: cfg.top_n]]
            new = {code: 1 / len(top) for code in top} if top else {}
            turnover = sum(abs(new.get(k, 0) - weights.get(k, 0)) for k in set(new) | set(weights))
            equity *= 1 - turnover * COST_PER_SIDE
            weights = new
            prev_close = {code: _last_close(data[code], day) for code in weights}
        curve.append(equity)
    return _metrics(curve, calendar, [], 1.0)


# ── 지표 ─────────────────────────────────────────────────────

def _metrics(curve, calendar, trades, exposure) -> dict:
    years = (calendar[-1] - calendar[0]).days / 365.25
    peak, mdd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    wins = [t for t in trades if t.pnl > 0]
    return {
        "cagr": (curve[-1] / curve[0]) ** (1 / years) - 1,
        "mdd": mdd,
        "total": curve[-1] / curve[0] - 1,
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else None,
        "avg_days": sum(t.days for t in trades) / len(trades) if trades else None,
        "exposure": exposure,
        "reasons": _count(t.reason for t in trades),
    }


def _count(items) -> dict:
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def _fmt(name: str, m: dict) -> str:
    wr = f"{m['win_rate'] * 100:5.1f}%" if m["win_rate"] is not None else "    -"
    ad = f"{m['avg_days']:5.1f}" if m["avg_days"] is not None else "    -"
    return (f"| {name} | {m['cagr'] * 100:6.2f}% | {m['mdd'] * 100:6.2f}% | {m['total'] * 100:7.1f}% "
            f"| {m['trades']} | {wr} | {ad} | {m['exposure'] * 100:5.1f}% |")


def variants() -> dict[str, DarvasEtfSettings]:
    base = DarvasEtfSettings()
    legacy = replace(
        base, buy_legs=(Leg(25, 1.0),), sell_legs=(Leg(50, 0.5), Leg(90, 0.5)),
        stop=StopSettings(close_below_bottom_pct=3.0, intraday_hard_pct=3.0, max_hold_days=20),
    )
    return {
        "기본안(가중 모멘텀, 4매수/2매도)": base,
        "대안A(12-1 모멘텀)": replace(base, momentum=MomentumSettings(method=MOMENTUM_12_1)),
        "대안B(변동성 조정)": replace(base, momentum=MomentumSettings(method=MOMENTUM_VOL_ADJUSTED)),
        "비교: 기존 다바스 규칙 근사(1매수/2매도)": legacy,
    }


def sensitivity() -> dict[str, DarvasEtfSettings]:
    base = DarvasEtfSettings()
    return {
        "민감도: 횡보 박스만": replace(base, box=replace(base.box, trends=("sideways",))),
        "민감도: 박스 폭 6% 이상": replace(base, box=replace(base.box, min_height_pct=6.0)),
        "민감도: 종가 손절 없음(장중 −6%만)": replace(base, stop=replace(base.stop, close_below_bottom_pct=50.0)),
        "민감도: 매도 1분할(상단)": replace(base, sell_legs=(Leg(100, 1.0),)),
        "민감도: 매수 0/−10/−20/−30%, 손절 −8/−10%": replace(
            base, buy_legs=(Leg(0, .25), Leg(-10, .25), Leg(-20, .25), Leg(-30, .25)),
            stop=replace(base.stop, close_below_bottom_pct=8.0, intraday_hard_pct=10.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="/tmp/darvas_etf_cache")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--sensitivity", action="store_true", help="민감도 변형도 실행")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.cache)
    data = load(args.cache)
    start = dt.date.fromisoformat(args.start)
    calendar = [d for d in data[BENCHMARK].dates if d >= start]
    print(f"ETF {len(data)}개, 기간 {calendar[0]} ~ {calendar[-1]} ({len(calendar)}거래일)\n")
    print("| 구분 | CAGR | MDD | 누적 | 라운드 | 승률 | 평균 보유일 | 평균 투자비중 |")
    print("|---|---|---|---|---|---|---|---|")
    print(_fmt("비교: KODEX 200 보유", buy_and_hold(data[BENCHMARK], calendar)))
    print(_fmt("비교: 모멘텀 상위 20 동일가중 보유", momentum_hold(data, calendar, DarvasEtfSettings())))
    runs = {**variants(), **(sensitivity() if args.sensitivity else {})}
    for name, cfg in runs.items():
        m = simulate(data, calendar, cfg)
        print(_fmt(name, m) + f"  청산 사유 {m['reasons']}", flush=True)


if __name__ == "__main__":
    main()
