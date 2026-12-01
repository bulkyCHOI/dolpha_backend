"""급등테마(theme_surge) 전략 A(현행 origin/main) vs B(PR #11) 백테스트 비교 및 Walk-Forward 최적화.

읽기 전용 분석 스크립트:
- 운영 DB는 읽기(SELECT)만 수행하며 쓰기 금지.
- 텔레그램 알림/주문/서버 실행 없음.
- 미래참조(Look-ahead bias) 없이 1분봉을 시간순으로 재생.
"""

from __future__ import annotations

import datetime as dt
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import django
import pytz

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "dolpha.settings")
django.setup()

from myweb.models import IndexOHLCV, StockMinuteOhlcv, ThemeLeaderCandidate  # noqa: E402

KST = pytz.timezone("Asia/Seoul")
ROUND_TRIP_COST_PCT = 0.25  # 수수료 + 세금 + 슬리피지 포함 왕복 비용 (%)


@dataclass
class StrategyConfig:
    name: str
    # 주도주 선정
    w_change: float = 0.3
    w_value: float = 0.7
    w_turnover: float = 0.0
    use_log_value: bool = False
    max_market_cap: int = 0  # 0이면 상한 없음

    # 진입 판정
    pivot_window: int = 20
    pivot_right_window: int = 20
    entry_min_bars: int = 35
    pullback_max_bars: Optional[int] = None
    max_rise_from_open_pct: Optional[float] = None
    pullback_min_pct: float = 0.5
    pullback_max_pct: float = 6.0
    pullback_vol_ratio_max: float = 1.05
    breakout_buffer_pct: float = 0.3
    breakout_vol_ratio_min: float = 1.5

    # 분할 진입
    entry_stages: tuple[tuple[float, float], ...] = ((0.0, 100.0),)  # (t_mult, weight_pct)

    # 분할 익절 및 트레일링
    exit_stages: tuple[tuple[float, float], ...] = ((1.5, 25.0), (3.0, 35.0), (4.5, 20.0))
    trailing_start_t: float = 1.5
    trailing_bar_count: int = 3
    target_price_base: str = "avg"  # "avg" or "initial"


@dataclass
class TradeRecord:
    date: dt.date
    stock_code: str
    stock_name: str
    entry_time: dt.datetime
    exit_time: dt.datetime
    entry_price: float
    exit_price: float
    net_pnl_pct: float
    hold_minutes: float
    exit_reason: str
    is_bearish: bool


def _min_max_norm(values: list[float]) -> list[float]:
    if not values:
        return []
    mn, mx = min(values), max(values)
    if mx <= mn:
        return [1.0 for _ in values]
    return [(v - mn) / (mx - mn) for v in values]


def load_all_data():
    print(">> [1/4] DB 데이터 메모리 로딩 중...")
    # 1. 지수 데이터 (하락장 판별용: 전일 종가 < 20일 이평)
    bearish_map: dict[dt.date, bool] = {}
    idx_data: dict[str, list[tuple[dt.date, float]]] = {}
    for code in ("0001", "1001"):
        rows = list(
            IndexOHLCV.objects.filter(code_id=code)
            .order_by("date")
            .values_list("date", "close")
        )
        idx_data[code] = [(d, float(c)) for d, c in rows]

    def _below_ma_map(rows: list[tuple[dt.date, float]], period: int = 20) -> dict[dt.date, bool]:
        res = {}
        for i in range(period, len(rows)):
            # rows[i][0] 날짜 기준 전일(i-1)까지 20일
            prev_close = rows[i - 1][1]
            ma20 = sum(r[1] for r in rows[i - period : i]) / period
            res[rows[i][0]] = prev_close < ma20
        return res

    k_map = _below_ma_map(idx_data["0001"])
    q_map = _below_ma_map(idx_data["1001"])
    for d in set(k_map.keys()) & set(q_map.keys()):
        bearish_map[d] = k_map[d] and q_map[d]

    # 2. 1분봉 데이터
    bars_by_key: dict[tuple[dt.date, str], list[dict]] = defaultdict(list)
    ohlcv_qs = StockMinuteOhlcv.objects.filter(
        bar_datetime__gte=dt.datetime(2026, 8, 18, 0, 0, tzinfo=pytz.UTC)
    ).order_by("bar_datetime").values(
        "stock_code", "bar_datetime", "open", "high", "low", "close", "volume"
    )
    for row in ohlcv_qs.iterator(chunk_size=10000):
        kst_dt = row["bar_datetime"].astimezone(KST)
        bars_by_key[(kst_dt.date(), row["stock_code"])].append({
            "dt": kst_dt,
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        })

    # 3. 테마 주도주 후보 데이터
    candidates_by_slot: dict[tuple[dt.date, dt.time, str], list[dict]] = defaultdict(list)
    cand_qs = ThemeLeaderCandidate.objects.filter(
        date__gte=dt.date(2026, 8, 18)
    ).values(
        "date", "slot_time", "theme_name", "stock_code", "stock_name",
        "price", "change_rate", "trading_value", "market_cap"
    )
    for row in cand_qs.iterator(chunk_size=10000):
        candidates_by_slot[(row["date"], row["slot_time"], row["theme_name"])].append(row)

    print(f"   - 분봉 (날짜, 종목) 세트: {len(bars_by_key)}개")
    print(f"   - 테마 슬롯 그룹: {len(candidates_by_slot)}개")
    return bearish_map, bars_by_key, candidates_by_slot


def select_leaders_for_config(
    cfg: StrategyConfig,
    candidates_by_slot: dict[tuple[dt.date, dt.time, str], list[dict]],
) -> dict[tuple[dt.date, str], tuple[dt.time, str]]:
    """각 (날짜, 종목)별로 가장 먼저 주도주 1등으로 선정된 (시각, 종목명)을 반환."""
    first_selected: dict[tuple[dt.date, str], tuple[dt.time, str]] = {}
    for (d, slot_t, _theme), items in sorted(candidates_by_slot.items()):
        eligible = [s for s in items if s["price"] > 0 and s["change_rate"] >= 1.0]
        if not eligible:
            continue
        if cfg.max_market_cap > 0:
            non_mega = [
                s for s in eligible
                if (0 < (s["market_cap"] or 0) <= cfg.max_market_cap) or (s["market_cap"] or 0) <= 0
            ]
            if non_mega:
                eligible = non_mega

        if cfg.use_log_value:
            val_scores = _min_max_norm([math.log1p(max(0, s["trading_value"] or 0)) for s in eligible])
        else:
            val_scores = _min_max_norm([float(s["trading_value"] or 0) for s in eligible])

        rate_scores = _min_max_norm([float(s["change_rate"] or 0) for s in eligible])
        turn_scores = _min_max_norm([
            (float(s["trading_value"] or 0) / float(s["market_cap"]))
            if (s["market_cap"] or 0) > 0 else 0.0
            for s in eligible
        ])

        best_idx = 0
        best_score = -1.0
        for idx, s in enumerate(eligible):
            sc = (
                cfg.w_change * rate_scores[idx]
                + cfg.w_value * val_scores[idx]
                + cfg.w_turnover * turn_scores[idx]
            )
            if sc > best_score:
                best_score = sc
                best_idx = idx

        winner = eligible[best_idx]
        key = (d, winner["stock_code"])
        if key not in first_selected or slot_t < first_selected[key][0]:
            first_selected[key] = (slot_t, winner["stock_name"] or winner["stock_code"])

    return first_selected


def _find_swing_high(bars: list[dict], cfg: StrategyConfig) -> Optional[tuple[int, float]]:
    if len(bars) < cfg.entry_min_bars:
        return None
    exclude_last = 1
    r_win = cfg.pivot_right_window
    l_win = cfg.pivot_window
    last_idx = len(bars) - exclude_last - r_win
    for i in range(last_idx, l_win - 1, -1):
        cand_high = bars[i]["high"]
        left_max = max(bars[j]["high"] for j in range(i - l_win, i))
        right_bars = bars[i + 1 : len(bars) - exclude_last]
        if not right_bars:
            continue
        right_max = max(b["high"] for b in right_bars)
        if cand_high >= left_max and cand_high > right_max:
            return i, cand_high
    return None


def simulate_strategy(
    cfg: StrategyConfig,
    bearish_map: dict[dt.date, bool],
    bars_by_key: dict[tuple[dt.date, str], list[dict]],
    candidates_by_slot: dict[tuple[dt.date, dt.time, str], list[dict]],
    date_min: Optional[dt.date] = None,
    date_max: Optional[dt.date] = None,
) -> list[TradeRecord]:
    selected = select_leaders_for_config(cfg, candidates_by_slot)
    trades: list[TradeRecord] = []

    for (d, code), (slot_t, stock_name) in sorted(selected.items()):
        if date_min and d < date_min:
            continue
        if date_max and d > date_max:
            continue
        bars = bars_by_key.get((d, code))
        if not bars or len(bars) < cfg.entry_min_bars:
            continue

        day_open = bars[0]["open"]
        if day_open <= 0:
            continue

        # 1. 진입 탐색 (slot_t 이후 봉부터, 미래참조 없이 순차 탐색)
        entry_idx = None
        prev_high = 0.0
        pullback_low = 0.0

        for idx in range(cfg.entry_min_bars - 1, len(bars) - 1):
            bar_t = bars[idx]["dt"].time()
            if bar_t < slot_t:
                continue
            if bar_t >= dt.time(15, 0):
                break

            window = bars[max(0, idx + 1 - 120) : idx + 1]
            swing = _find_swing_high(window, cfg)
            if swing is None:
                continue
            s_idx, s_price = swing
            pb_bars = window[s_idx + 1 : len(window) - 1]
            pb_cnt = len(pb_bars)
            if pb_cnt < 2:
                continue
            if cfg.pullback_max_bars is not None and pb_cnt > cfg.pullback_max_bars:
                continue

            pb_low = min(b["low"] for b in pb_bars)
            depth_pct = (s_price - pb_low) / s_price * 100.0
            if depth_pct < cfg.pullback_min_pct or depth_pct > cfg.pullback_max_pct:
                continue

            if cfg.max_rise_from_open_pct is not None:
                rise_pct = (pb_low - day_open) / day_open * 100.0
                if rise_pct > cfg.max_rise_from_open_pct:
                    continue

            rise_bars = window[max(0, s_idx - pb_cnt) : s_idx + 1]
            pb_vol = sum(b["volume"] for b in pb_bars) / pb_cnt
            rise_vol = sum(b["volume"] for b in rise_bars) / max(1, len(rise_bars))
            if rise_vol > 0 and (pb_vol / rise_vol) > cfg.pullback_vol_ratio_max:
                continue

            # 돌파 판정
            cur_bar = window[-1]
            req_price = s_price * (1.0 + cfg.breakout_buffer_pct / 100.0)
            if cur_bar["close"] < req_price:
                continue

            avg_vol_bars = window[max(0, len(window) - 21) : len(window) - 1]
            avg_vol = sum(b["volume"] for b in avg_vol_bars) / max(1, len(avg_vol_bars))
            if avg_vol > 0 and (cur_bar["volume"] / avg_vol) < cfg.breakout_vol_ratio_min:
                continue

            entry_idx = idx
            prev_high = s_price
            pullback_low = pb_low
            break

        if entry_idx is None:
            continue

        # 2. 포지션 진입 및 청산 시뮬레이션
        init_price = bars[entry_idx]["close"]
        t_val = init_price - pullback_low
        if t_val <= 0:
            continue

        stop_price = pullback_low
        # 분할 진입 상태
        first_w = cfg.entry_stages[0][1] / 100.0
        filled_weight = first_w
        total_cost = init_price * first_w
        avg_price = init_price
        pending_entries = list(cfg.entry_stages[1:])

        remaining_weight = first_w
        realized_pnl_weighted = 0.0
        completed_exit_stages = set()
        trailing_active = False

        exit_idx = len(bars) - 1
        exit_reason = "장마감청산"
        last_exit_price = bars[-1]["close"]

        for j in range(entry_idx + 1, len(bars)):
            b = bars[j]
            b_t = b["dt"].time()

            # 강제 청산 시각 (15:20)
            if b_t >= dt.time(15, 20):
                realized_pnl_weighted += remaining_weight * ((b["close"] - avg_price) / avg_price * 100.0)
                remaining_weight = 0.0
                exit_idx = j
                exit_reason = "장마감청산"
                last_exit_price = b["close"]
                break

            # 손절 체크 (장중 저가 기준)
            if b["low"] <= stop_price:
                realized_pnl_weighted += remaining_weight * ((stop_price - avg_price) / avg_price * 100.0)
                remaining_weight = 0.0
                exit_idx = j
                exit_reason = "손절"
                last_exit_price = stop_price
                break

            # 추가 분할 진입 체크
            still_pending = []
            for t_mult, w_pct in pending_entries:
                add_target = init_price + t_mult * t_val
                if b["high"] >= add_target:
                    w = w_pct / 100.0
                    total_cost += add_target * w
                    filled_weight += w
                    remaining_weight += w
                    avg_price = total_cost / filled_weight
                else:
                    still_pending.append((t_mult, w_pct))
            pending_entries = still_pending

            base_p = init_price if cfg.target_price_base == "initial" else avg_price

            # 분할 익절 체크
            for st_idx, (t_mult, sell_pct) in enumerate(cfg.exit_stages):
                if st_idx in completed_exit_stages:
                    continue
                target_p = base_p + t_mult * t_val
                if b["high"] >= target_p and remaining_weight > 0:
                    sell_w = min(remaining_weight, filled_weight * (sell_pct / 100.0))
                    realized_pnl_weighted += sell_w * ((target_p - avg_price) / avg_price * 100.0)
                    remaining_weight -= sell_w
                    completed_exit_stages.add(st_idx)

            if remaining_weight <= 1e-6:
                exit_idx = j
                exit_reason = "전량익절"
                last_exit_price = b["close"]
                break

            # 트레일링 스탑
            if not trailing_active:
                if b["high"] >= base_p + cfg.trailing_start_t * t_val:
                    trailing_active = True
            else:
                prev_bars = bars[max(entry_idx, j - cfg.trailing_bar_count) : j]
                if prev_bars:
                    trail_line = min(pb["low"] for pb in prev_bars)
                    if b["close"] < trail_line:
                        realized_pnl_weighted += remaining_weight * ((b["close"] - avg_price) / avg_price * 100.0)
                        remaining_weight = 0.0
                        exit_idx = j
                        exit_reason = "트레일링"
                        last_exit_price = b["close"]
                        break

        if remaining_weight > 1e-6:
            realized_pnl_weighted += remaining_weight * ((bars[-1]["close"] - avg_price) / avg_price * 100.0)

        gross_pct = realized_pnl_weighted / filled_weight
        net_pct = gross_pct - ROUND_TRIP_COST_PCT
        hold_min = (bars[exit_idx]["dt"] - bars[entry_idx]["dt"]).total_seconds() / 60.0

        trades.append(TradeRecord(
            date=d,
            stock_code=code,
            stock_name=stock_name,
            entry_time=bars[entry_idx]["dt"],
            exit_time=bars[exit_idx]["dt"],
            entry_price=avg_price,
            exit_price=last_exit_price,
            net_pnl_pct=net_pct,
            hold_minutes=hold_min,
            exit_reason=exit_reason,
            is_bearish=bearish_map.get(d, False),
        ))

    return trades


def summarize_trades(trades: list[TradeRecord]) -> dict:
    n = len(trades)
    if n == 0:
        return {
            "rounds": 0, "win_rate": 0.0, "avg_pnl": 0.0,
            "pf": 0.0, "total_ret": 0.0, "mdd": 0.0, "avg_hold": 0.0,
        }
    wins = [t.net_pnl_pct for t in trades if t.net_pnl_pct > 0]
    losses = [abs(t.net_pnl_pct) for t in trades if t.net_pnl_pct < 0]
    sum_win = sum(wins)
    sum_loss = sum(losses)
    pf = (sum_win / sum_loss) if sum_loss > 0 else (99.9 if sum_win > 0 else 0.0)

    equity = 100.0
    peak = 100.0
    mdd = 0.0
    for t in trades:
        equity *= (1.0 + t.net_pnl_pct / 100.0)
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak * 100.0
        if dd > mdd:
            mdd = dd

    return {
        "rounds": n,
        "win_rate": len(wins) / n * 100.0,
        "avg_pnl": sum(t.net_pnl_pct for t in trades) / n,
        "pf": pf,
        "total_ret": equity - 100.0,
        "mdd": mdd,
        "avg_hold": sum(t.hold_minutes for t in trades) / n,
    }


def main():
    bearish_map, bars_by_key, candidates_by_slot = load_all_data()

    cfg_a = StrategyConfig(
        name="A(현행 origin/main)",
        w_change=0.3, w_value=0.7, w_turnover=0.0, use_log_value=False, max_market_cap=0,
        pivot_window=20, pivot_right_window=20, entry_min_bars=35,
        pullback_max_bars=None, max_rise_from_open_pct=None,
        entry_stages=((0.0, 100.0),),
        exit_stages=((1.5, 25.0), (3.0, 35.0), (4.5, 20.0)),
        trailing_start_t=1.5, trailing_bar_count=3, target_price_base="avg",
    )

    cfg_b = StrategyConfig(
        name="B(PR #11)",
        w_change=0.55, w_value=0.20, w_turnover=0.25, use_log_value=True, max_market_cap=3_000_000_000_000,
        pivot_window=20, pivot_right_window=6, entry_min_bars=27,
        pullback_max_bars=30, max_rise_from_open_pct=9.0,
        entry_stages=((0.0, 60.0), (0.5, 40.0)),
        exit_stages=((1.5, 40.0), (3.0, 50.0)),
        trailing_start_t=2.0, trailing_bar_count=10, target_price_base="initial",
    )

    print("\n>> [2/4] A vs B 전체 구간 비교")
    for cfg in (cfg_a, cfg_b):
        trades = simulate_strategy(cfg, bearish_map, bars_by_key, candidates_by_slot)
        s = summarize_trades(trades)
        print(f"[{cfg.name}] 라운드={s['rounds']}, 승률={s['win_rate']:.1f}%, 평균손익={s['avg_pnl']:+.2f}%, "
              f"PF={s['pf']:.2f}, 총수익률={s['total_ret']:+.2f}%, MDD={s['mdd']:.2f}%, 평균보유={s['avg_hold']:.1f}분")

        # 국면별
        bear_t = [t for t in trades if t.is_bearish]
        bull_t = [t for t in trades if not t.is_bearish]
        sb = summarize_trades(bear_t)
        su = summarize_trades(bull_t)
        print(f"   - 하락장: 라운드={sb['rounds']}, 승률={sb['win_rate']:.1f}%, 평균={sb['avg_pnl']:+.2f}%, PF={sb['pf']:.2f}, 총수익={sb['total_ret']:+.2f}%")
        print(f"   - 비하락장: 라운드={su['rounds']}, 승률={su['win_rate']:.1f}%, 평균={su['avg_pnl']:+.2f}%, PF={su['pf']:.2f}, 총수익={su['total_ret']:+.2f}%")

        # 월별
        by_month = defaultdict(list)
        for t in trades:
            by_month[t.date.strftime("%Y-%m")].append(t)
        for m in sorted(by_month.keys()):
            sm = summarize_trades(by_month[m])
            print(f"   - {m}: 라운드={sm['rounds']}, 승률={sm['win_rate']:.1f}%, 평균={sm['avg_pnl']:+.2f}%, PF={sm['pf']:.2f}, 총수익={sm['total_ret']:+.2f}%")

    # [3/4] Walk-forward 최적화 (학습: 2026-08-18 ~ 2026-10-15, 검증: 2026-10-16 ~ 2026-12-01)
    print("\n>> [3/4] Walk-Forward 최적화 (학습: ~10/15, 검증: 10/16~)")
    train_end = dt.date(2026, 10, 15)
    val_start = dt.date(2026, 10, 16)

    grid = []
    for r_win in (6, 10, 15):
        for max_rise in (7.0, 9.0, 12.0, None):
            for pb_max in (20, 30, None):
                for trail_t, trail_bars in ((1.5, 5), (2.0, 10), (2.5, 10)):
                    c = StrategyConfig(
                        name=f"rw{r_win}_mr{max_rise}_pb{pb_max}_tt{trail_t}_tb{trail_bars}",
                        w_change=0.55, w_value=0.20, w_turnover=0.25, use_log_value=True,
                        max_market_cap=3_000_000_000_000,
                        pivot_window=20, pivot_right_window=r_win, entry_min_bars=20 + r_win + 1,
                        pullback_max_bars=pb_max, max_rise_from_open_pct=max_rise,
                        entry_stages=((0.0, 60.0), (0.5, 40.0)),
                        exit_stages=((1.5, 40.0), (3.0, 50.0)),
                        trailing_start_t=trail_t, trailing_bar_count=trail_bars, target_price_base="initial",
                    )
                    tr_train = simulate_strategy(c, bearish_map, bars_by_key, candidates_by_slot, date_max=train_end)
                    s_train = summarize_trades(tr_train)
                    if s_train["rounds"] >= 15:
                        grid.append((s_train["pf"], s_train["total_ret"], c, s_train))

    grid.sort(key=lambda x: (x[0], x[1]), reverse=True)
    print(f"   - 학습 구간 유효 조합 수(라운드>=15): {len(grid)}개")
    for rank, (_, _, c, s_tr) in enumerate(grid[:10], 1):
        tr_val = simulate_strategy(c, bearish_map, bars_by_key, candidates_by_slot, date_min=val_start)
        s_val = summarize_trades(tr_val)
        print(f"   #{rank} {c.name}")
        print(f"      학습: 라운드={s_tr['rounds']}, 승률={s_tr['win_rate']:.1f}%, PF={s_tr['pf']:.2f}, 총수익={s_tr['total_ret']:+.2f}%, MDD={s_tr['mdd']:.2f}%")
        print(f"      검증: 라운드={s_val['rounds']}, 승률={s_val['win_rate']:.1f}%, PF={s_val['pf']:.2f}, 총수익={s_val['total_ret']:+.2f}%, MDD={s_val['mdd']:.2f}%")


if __name__ == "__main__":
    main()
