"""급등테마(theme_surge) 전략 A(현행 origin/main) vs B(PR #11) 포트폴리오 백테스트 및 정확도 검증.

읽기 전용 분석 스크립트:
- 운영 DB는 읽기(SELECT)만 수행하며 쓰기 금지.
- 텔레그램 알림/주문/서버 실행 없음.
- 미래참조(Look-ahead bias) 없이 1분봉을 시간순으로 재생.
- 운영 설정(동시 최대 보유 5종목, 종목당 20% 비중, 중복 진입 방지, 시장국면 필터 ON/OFF) 반영.
"""

from __future__ import annotations

import datetime as dt
import glob
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import django
import openpyxl
import pytz

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "dolpha.settings")
django.setup()

from dolpha.theme_surge.entry import check_theme_surge_entry  # noqa: E402
from dolpha.theme_surge.exit_rules import PositionState, evaluate_exit  # noqa: E402
from myweb.models import IndexOHLCV, StockMinuteOhlcv, ThemeLeaderCandidate, TradeEntry  # noqa: E402

KST = pytz.timezone("Asia/Seoul")
ROUND_TRIP_COST_PCT = 0.25  # 수수료 + 세금 + 슬리피지 포함 왕복 비용 (%)
MAX_CONCURRENT_POSITIONS = 5  # CANDIDATE_MAX_DEFAULT / DEFAULT_MAX_POSITION_PCT(20%)


@dataclass
class StrategyConfig:
    name: str
    # 주도주 선정
    w_change: float = 0.3
    w_value: float = 0.7
    w_turnover: float = 0.0
    use_log_value: bool = False
    max_market_cap: int = 0  # 0이면 상한 없음
    leader_top_k: int = 3    # 테마당 상위 K명 후보 편입 (LEADER_STORE_COUNT=3)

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
    entry_stages: tuple[tuple[float, float], ...] = ((0.0, 100.0),)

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
    print(">> [1/5] DB 데이터 메모리 로딩 중...")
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
            prev_close = rows[i - 1][1]
            ma20 = sum(r[1] for r in rows[i - period : i]) / period
            res[rows[i][0]] = prev_close < ma20
        return res

    k_map = _below_ma_map(idx_data["0001"])
    q_map = _below_ma_map(idx_data["1001"])
    for d in set(k_map.keys()) & set(q_map.keys()):
        bearish_map[d] = k_map[d] and q_map[d]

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

    # 2-1. 엑셀 백필 데이터 병합 (/Users/jaesungchoi/Project/Dolpha/backtest_data/minute/*.xlsx)
    excel_dir = Path("/Users/jaesungchoi/Project/Dolpha/backtest_data/minute")
    if excel_dir.exists():
        excel_loaded = 0
        for xlsx_path in sorted(excel_dir.glob("????-??-??.xlsx")):
            try:
                d_val = dt.date.fromisoformat(xlsx_path.stem)
                wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
                for sheet_name in wb.sheetnames:
                    if sheet_name == "_init_":
                        continue
                    key = (d_val, sheet_name)
                    if key in bars_by_key and len(bars_by_key[key]) > 0:
                        continue
                    ws = wb[sheet_name]
                    rows_iter = ws.iter_rows(values_only=True)
                    header = next(rows_iter, None)
                    if not header:
                        continue
                    parsed = []
                    for r in rows_iter:
                        if not r or not r[0]:
                            continue
                        dt_obj = dt.datetime.strptime(str(r[0]), "%Y-%m-%d %H:%M:%S")
                        parsed.append({
                            "dt": KST.localize(dt_obj),
                            "open": float(r[1] or 0),
                            "high": float(r[2] or 0),
                            "low": float(r[3] or 0),
                            "close": float(r[4] or 0),
                            "volume": float(r[5] or 0),
                        })
                    if parsed:
                        bars_by_key[key] = parsed
                        excel_loaded += 1
                wb.close()
            except Exception as e:
                print(f"   [WARN] 엑셀 로드 실패 ({xlsx_path.name}): {e}")
        print(f"   - 엑셀 백필 병합 세트: {excel_loaded}개")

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
    """테마당 상위 leader_top_k 후보를 선정해 최초 편입 (시각, 종목명) 반환."""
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

        scored = []
        for idx, s in enumerate(eligible):
            sc = (
                cfg.w_change * rate_scores[idx]
                + cfg.w_value * val_scores[idx]
                + cfg.w_turnover * turn_scores[idx]
            )
            scored.append((sc, s))
        scored.sort(key=lambda x: x[0], reverse=True)

        for _, winner in scored[: cfg.leader_top_k]:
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
    min_left = 3  # PIVOT_MIN_LEFT_BARS
    last_idx = len(bars) - exclude_last - r_win
    for i in range(last_idx, min_left - 1, -1):
        cand_high = bars[i]["high"]
        left = [bars[j]["high"] for j in range(max(0, i - l_win), i)]
        right_bars = bars[i + 1 : len(bars) - exclude_last]
        if len(left) < min_left or not right_bars:
            continue
        if cand_high >= max(left) and cand_high > max(b["high"] for b in right_bars):
            return i, cand_high
    return None


def simulate_strategy(
    cfg: StrategyConfig,
    bearish_map: dict[dt.date, bool],
    bars_by_key: dict[tuple[dt.date, str], list[dict]],
    candidates_by_slot: dict[tuple[dt.date, dt.time, str], list[dict]],
    date_min: Optional[dt.date] = None,
    date_max: Optional[dt.date] = None,
    regime_filter: bool = False,
    preselected: Optional[dict[tuple[dt.date, str], tuple[dt.time, str]]] = None,
) -> list[TradeRecord]:
    selected = preselected if preselected is not None else select_leaders_for_config(cfg, candidates_by_slot)
    raw_trades: list[TradeRecord] = []

    for (d, code), (slot_t, stock_name) in sorted(selected.items()):
        if date_min and d < date_min:
            continue
        if date_max and d > date_max:
            continue
        is_bear = bearish_map.get(d, False)
        if regime_filter and is_bear:
            continue

        bars = bars_by_key.get((d, code))
        if not bars or len(bars) < cfg.entry_min_bars:
            continue

        day_open = bars[0]["open"]
        if day_open <= 0:
            continue

        entry_idx = None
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

            cur_bar = window[-1]
            req_price = s_price * (1.0 + cfg.breakout_buffer_pct / 100.0)
            if cur_bar["close"] < req_price:
                continue

            avg_vol_bars = window[max(0, len(window) - 21) : len(window) - 1]
            avg_vol = sum(b["volume"] for b in avg_vol_bars) / max(1, len(avg_vol_bars))
            if avg_vol > 0 and (cur_bar["volume"] / avg_vol) < cfg.breakout_vol_ratio_min:
                continue

            entry_idx = idx
            pullback_low = pb_low
            break

        if entry_idx is None:
            continue

        init_price = bars[entry_idx]["close"]
        t_val = init_price - pullback_low
        if t_val <= 0:
            continue

        stop_price = pullback_low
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

            if b_t >= dt.time(15, 20):
                realized_pnl_weighted += remaining_weight * ((b["close"] - avg_price) / avg_price * 100.0)
                remaining_weight = 0.0
                exit_idx = j
                exit_reason = "장마감청산"
                last_exit_price = b["close"]
                break

            if b["low"] <= stop_price:
                realized_pnl_weighted += remaining_weight * ((stop_price - avg_price) / avg_price * 100.0)
                remaining_weight = 0.0
                exit_idx = j
                exit_reason = "손절"
                last_exit_price = stop_price
                break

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

        raw_trades.append(TradeRecord(
            date=d, stock_code=code, stock_name=stock_name,
            entry_time=bars[entry_idx]["dt"], exit_time=bars[exit_idx]["dt"],
            entry_price=avg_price, exit_price=last_exit_price,
            net_pnl_pct=net_pct, hold_minutes=hold_min,
            exit_reason=exit_reason, is_bearish=is_bear,
        ))

    # 동시 최대 보유 포지션 수(MAX_CONCURRENT_POSITIONS=5) 적용
    raw_trades.sort(key=lambda t: t.entry_time)
    accepted: list[TradeRecord] = []
    active_exits: list[dt.datetime] = []
    for t in raw_trades:
        active_exits = [et for et in active_exits if et > t.entry_time]
        if len(active_exits) < MAX_CONCURRENT_POSITIONS:
            accepted.append(t)
            active_exits.append(t.exit_time)

    return accepted


def summarize_trades(trades: list[TradeRecord], position_weight: float = 0.20) -> dict:
    """종목당 20% 비중(DEFAULT_MAX_POSITION_PCT=20%) 기준 포트폴리오 수익률 및 MDD 계산."""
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
        equity *= (1.0 + (t.net_pnl_pct * position_weight) / 100.0)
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


def validate_replay_accuracy(bearish_map, bars_by_key, candidates_by_slot):
    print("\n>> [2/5] 실제 TradeEntry(8/25~11/19, 58라운드) 대비 재생 정확도 검증")
    qs = TradeEntry.objects.filter(
        trading_config__strategy_type="theme_surge",
        status="FILLED",
        filled_at__gte=dt.datetime(2026, 8, 25, 0, 0, tzinfo=KST),
        filled_at__lte=dt.datetime(2026, 11, 19, 23, 59, tzinfo=KST),
    ).order_by("filled_at")

    actual_by_key: dict[tuple[dt.date, str], list] = defaultdict(list)
    for te in qs:
        d = te.filled_at.astimezone(KST).date()
        actual_by_key[(d, te.stock_code)].append(te)

    # 시점별 파라미터 이력 적용 (8/25~8/29 초기, 8/30~10/18 P1/P1.5, 10/19~11/19 조정)
    cfg_p0 = StrategyConfig(name="P0", entry_min_bars=45, pullback_min_pct=1.0, pullback_vol_ratio_max=0.9)
    cfg_p1 = StrategyConfig(name="P1", entry_min_bars=35, pullback_min_pct=0.5, pullback_vol_ratio_max=1.05)

    pre_a = select_leaders_for_config(cfg_p1, candidates_by_slot)
    tr_p0 = simulate_strategy(cfg_p0, bearish_map, bars_by_key, candidates_by_slot, dt.date(2026, 8, 25), dt.date(2026, 8, 29), preselected=pre_a)
    tr_p1 = simulate_strategy(cfg_p1, bearish_map, bars_by_key, candidates_by_slot, dt.date(2026, 8, 30), dt.date(2026, 11, 19), preselected=pre_a)
    sim_all = tr_p0 + tr_p1
    sim_map = {(t.date, t.stock_code): t for t in sim_all}

    matched = set(actual_by_key.keys()) & set(sim_map.keys())
    match_rate = len(matched) / len(actual_by_key) * 100.0
    print(f"   - 실제 TradeEntry: {len(actual_by_key)}라운드 | 시점별 재생: {len(sim_map)}라운드 | 일치: {len(matched)}건 ({match_rate:.1f}%)")

    # 불일치 원인 분류
    missing_ohlcv = 0
    not_in_leader = 0
    filter_rejected = 0
    for k in actual_by_key:
        if k in sim_map:
            continue
        if k not in bars_by_key:
            missing_ohlcv += 1
        elif k not in pre_a:
            not_in_leader += 1
        else:
            filter_rejected += 1
    print(f"   - 불일치 원인({len(actual_by_key)-len(matched)}건): 분봉누락={missing_ohlcv}건, 후보미선정={not_in_leader}건, 진입필터탈락={filter_rejected}건")


def estimate_backfill_scope(bars_by_key, candidates_by_slot):
    print("\n>> [3/5] 표본 확대(분봉 백필 필요량) 추정")
    cand_keys = set((d, row["stock_code"]) for (d, _, _), items in candidates_by_slot.items() for row in items)
    missing = [k for k in cand_keys if k not in bars_by_key]
    print(f"   - 전체 후보 (날짜, 종목) 세트: {len(cand_keys)}개 | 분봉 보유: {len(cand_keys)-len(missing)}개 | 누락: {len(missing)}개")


def main():
    bearish_map, bars_by_key, candidates_by_slot = load_all_data()
    validate_replay_accuracy(bearish_map, bars_by_key, candidates_by_slot)
    estimate_backfill_scope(bars_by_key, candidates_by_slot)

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

    pre_a = select_leaders_for_config(cfg_a, candidates_by_slot)
    pre_b = select_leaders_for_config(cfg_b, candidates_by_slot)

    print("\n>> [4/5] 포트폴리오 기준 A vs B (시장국면 필터 OFF vs ON)")
    for cfg, pre in ((cfg_a, pre_a), (cfg_b, pre_b)):
        for r_on in (False, True):
            tr = simulate_strategy(cfg, bearish_map, bars_by_key, candidates_by_slot, regime_filter=r_on, preselected=pre)
            s = summarize_trades(tr)
            label = "필터 ON " if r_on else "필터 OFF"
            print(f"   [{cfg.name} | {label}] 라운드={s['rounds']}, 승률={s['win_rate']:.1f}%, 평균={s['avg_pnl']:+.2f}%, "
                  f"PF={s['pf']:.2f}, 총수익={s['total_ret']:+.2f}%, MDD={s['mdd']:.2f}%, 보유={s['avg_hold']:.1f}분")

    print("\n>> [5/5] B 팩터 Walk-Forward 최적화 (학습: ~10/15, 검증: 10/16~)")
    train_end = dt.date(2026, 10, 15)
    val_start = dt.date(2026, 10, 16)
    grid = []
    for r_win in (6, 10):
        for max_rise in (9.0, 12.0, None):
            for pb_max in (30, None):
                for trail_t, trail_bars in ((1.5, 5), (2.0, 10)):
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
                    tr_tr = simulate_strategy(c, bearish_map, bars_by_key, candidates_by_slot, date_max=train_end, preselected=pre_b)
                    s_tr = summarize_trades(tr_tr)
                    if s_tr["rounds"] >= 20:
                        grid.append((s_tr["pf"], s_tr["total_ret"], c, s_tr))

    grid.sort(key=lambda x: (x[0], x[1]), reverse=True)
    for rank, (_, _, c, s_tr) in enumerate(grid[:6], 1):
        tr_val = simulate_strategy(c, bearish_map, bars_by_key, candidates_by_slot, date_min=val_start, preselected=pre_b)
        s_val = summarize_trades(tr_val)
        print(f"   #{rank} {c.name} | 학습: {s_tr['rounds']}건 승률{s_tr['win_rate']:.1f}% PF={s_tr['pf']:.2f} {s_tr['total_ret']:+.2f}% "
              f"| 검증: {s_val['rounds']}건 승률{s_val['win_rate']:.1f}% PF={s_val['pf']:.2f} {s_val['total_ret']:+.2f}% MDD={s_val['mdd']:.2f}%")


if __name__ == "__main__":
    main()
