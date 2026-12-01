"""운영 코드(check_theme_surge_entry + evaluate_exit) 직접 호출 기반 백테스트 및 58라운드 오차 검증."""

from __future__ import annotations

import datetime as dt
import os
import sys
from collections import defaultdict

import django
import pytz

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "dolpha.settings")
django.setup()

import dolpha.theme_surge.config as ts_cfg  # noqa: E402
from dolpha.theme_surge.entry import check_theme_surge_entry  # noqa: E402
from dolpha.theme_surge.exit_rules import ExitSettings, evaluate_exit  # noqa: E402
from myweb.models import TradeEntry  # noqa: E402
from scripts.backtest_theme_surge_ab import (  # noqa: E402
    ROUND_TRIP_COST_PCT,
    StrategyConfig,
    TradeRecord,
    load_all_data,
    select_leaders_for_config,
    summarize_trades,
)

KST = pytz.timezone("Asia/Seoul")
MAX_CONCURRENT_POSITIONS = 5


def simulate_operational(
    cfg: StrategyConfig,
    bearish_map: dict[dt.date, bool],
    bars_by_key: dict[tuple[dt.date, str], list[dict]],
    candidates_by_slot: dict[tuple[dt.date, dt.time, str], list[dict]],
    date_min: dt.date | None = None,
    date_max: dt.date | None = None,
    regime_filter: bool = False,
    preselected: dict | None = None,
) -> list[TradeRecord]:
    # config 모듈 파라미터 임시 주입 (A/B 전환용)
    ts_cfg.PIVOT_WINDOW = cfg.pivot_window
    ts_cfg.ENTRY_MIN_BARS = cfg.entry_min_bars
    ts_cfg.PULLBACK_MIN_PCT = cfg.pullback_min_pct
    ts_cfg.PULLBACK_MAX_PCT = cfg.pullback_max_pct
    ts_cfg.PULLBACK_VOLUME_RATIO_MAX = cfg.pullback_vol_ratio_max
    ts_cfg.BREAKOUT_BUFFER_PCT = cfg.breakout_buffer_pct
    ts_cfg.BREAKOUT_VOLUME_RATIO_MIN = cfg.breakout_vol_ratio_min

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
        if not bars or len(bars) < 7:
            continue

        fmt_bars = [{
            "datetime": b["dt"].strftime("%Y-%m-%d %H:%M:%S"),
            "open": b["open"], "high": b["high"], "low": b["low"],
            "close": b["close"], "volume": b["volume"],
        } for b in bars]

        entry_idx = None
        pullback_low = 0.0
        prev_high = 0.0

        for idx in range(6, len(bars) - 1):
            bar_t = bars[idx]["dt"].time()
            if bar_t < slot_t:
                continue
            if bar_t >= dt.time(15, 0):
                break
            dec = check_theme_surge_entry(
                stock_code=code,
                current_price=bars[idx]["high"],
                use_foreign_filter=False,
                bars=fmt_bars[: idx + 1],
            )
            if dec.passed:
                entry_idx = idx
                pullback_low = dec.pullback_low
                prev_high = dec.prev_high
                break

        if entry_idx is None:
            continue

        req_price = prev_high * (1.0 + cfg.breakout_buffer_pct / 100.0)
        init_price = max(bars[entry_idx]["open"], req_price)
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
        completed_stages: list[int] = []
        trailing_started = False
        trailing_line = None

        exit_idx = len(bars) - 1
        exit_reason = "장마감청산"
        last_exit_price = bars[-1]["close"]

        for j in range(entry_idx + 1, len(bars)):
            b = bars[j]
            b_t = b["dt"].time()

            # 추가 분할 진입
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
            if trailing_started and j - entry_idx >= 1:
                prev_b = bars[max(entry_idx, j - cfg.trailing_bar_count) : j]
                if prev_b:
                    trailing_line = min(pb["low"] for pb in prev_b)

            ev = evaluate_exit(
                ExitSettings(
                    use_own_exit=True,
                    max_loss_pct=1.0,
                    max_position_pct=20.0,
                    stages=cfg.exit_stages,
                    use_trailing=True,
                    trailing_start_t=cfg.trailing_start_t,
                    trailing_bar_unit="1m",
                    trailing_bar_count=cfg.trailing_bar_count,
                    force_exit_enabled=True,
                    force_exit_time=dt.time(15, 20),
                    overnight_enabled=False,
                    overnight_conditions=(),
                    overnight_min_count=0,
                    overnight_max_days=0,
                ),
                avg_price=base_p,
                current_price=b["close"],
                stop_price=stop_price,
                t_value=t_val,
                peak_price=None,
                completed_stages=completed_stages,
                trailing_started=trailing_started,
                trailing_line=trailing_line,
                now=b["dt"].replace(tzinfo=None),
            )
            if not trailing_started and b["high"] >= base_p + cfg.trailing_start_t * t_val:
                trailing_started = True

            if ev.should_exit:
                if ev.stage is not None and ev.sell_pct < 100.0:
                    sell_w = min(remaining_weight, filled_weight * (ev.sell_pct / 100.0))
                    realized_pnl_weighted += sell_w * ((b["close"] - avg_price) / avg_price * 100.0)
                    remaining_weight -= sell_w
                    completed_stages.append(ev.stage)
                    if remaining_weight <= 1e-6:
                        exit_idx = j
                        exit_reason = ev.reason
                        last_exit_price = b["close"]
                        break
                else:
                    realized_pnl_weighted += remaining_weight * ((b["close"] - avg_price) / avg_price * 100.0)
                    remaining_weight = 0.0
                    exit_idx = j
                    exit_reason = ev.reason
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

    raw_trades.sort(key=lambda t: t.entry_time)
    accepted: list[TradeRecord] = []
    active_exits: list[dt.datetime] = []
    for t in raw_trades:
        active_exits = [et for et in active_exits if et > t.entry_time]
        if len(active_exits) < MAX_CONCURRENT_POSITIONS:
            accepted.append(t)
            active_exits.append(t.exit_time)
    return accepted


def main():
    bearish_map, bars_by_key, candidates_by_slot = load_all_data()

    cfg_a = StrategyConfig(
        name="A(현행 origin/main)",
        w_change=0.3, w_value=0.7, w_turnover=0.0, use_log_value=False, max_market_cap=0,
        pivot_window=20, pivot_right_window=20, entry_min_bars=35,
        entry_stages=((0.0, 100.0),),
        exit_stages=((1.5, 25.0), (3.0, 35.0), (4.5, 20.0)),
        trailing_start_t=1.5, trailing_bar_count=3, target_price_base="avg",
    )
    cfg_b = StrategyConfig(
        name="B(PR #11)",
        w_change=0.55, w_value=0.20, w_turnover=0.25, use_log_value=True, max_market_cap=3_000_000_000_000,
        pivot_window=20, pivot_right_window=6, entry_min_bars=27,
        entry_stages=((0.0, 60.0), (0.5, 40.0)),
        exit_stages=((1.5, 40.0), (3.0, 50.0)),
        trailing_start_t=2.0, trailing_bar_count=10, target_price_base="initial",
    )

    pre_a = select_leaders_for_config(cfg_a, candidates_by_slot)
    pre_b = select_leaders_for_config(cfg_b, candidates_by_slot)

    # 1. 실매매 기간(8/25~11/19) 전체 재생 및 40건 손익 오차
    print("\n=== [1] 실매매 기간(8/25~11/19) 새 재생기 결과 및 손익 오차 ===")
    tr_825 = simulate_operational(cfg_a, bearish_map, bars_by_key, candidates_by_slot, dt.date(2026, 8, 25), dt.date(2026, 11, 19), preselected=pre_a)
    s_825 = summarize_trades(tr_825)
    print(f"새 재생기(8/25~11/19): 라운드={s_825['rounds']}, 승률={s_825['win_rate']:.1f}%, PF={s_825['pf']:.2f}, 총수익={s_825['total_ret']:+.2f}%, MDD={s_825['mdd']:.2f}%")

    qs = TradeEntry.objects.filter(
        trading_config__strategy_type="theme_surge", status="FILLED",
        filled_at__gte=dt.datetime(2026, 8, 25, 0, 0, tzinfo=KST),
        filled_at__lte=dt.datetime(2026, 11, 19, 23, 59, tzinfo=KST),
    )
    actual_pnl = defaultdict(list)
    for te in qs:
        if te.profit_loss_percent is not None:
            actual_pnl[(te.filled_at.astimezone(KST).date(), te.stock_code)].append(float(te.profit_loss_percent))

    sim_map = {(t.date, t.stock_code): t.net_pnl_pct for t in tr_825}
    diffs = [sim_map[k] - (sum(v) / len(v)) for k, v in actual_pnl.items() if k in sim_map]
    print(f"손익 대조 가능 라운드: {len(diffs)}건 | 오차 평균={sum(diffs)/len(diffs):+.2f}%p, 절대오차 평균={sum(abs(x) for x in diffs)/len(diffs):.2f}%p, 합계={sum(diffs):+.2f}%p")

    # 2. A vs B x 국면필터 ON/OFF
    print("\n=== [2] 새 재생기 A vs B (국면필터 OFF vs ON) ===")
    for cfg, pre in ((cfg_a, pre_a), (cfg_b, pre_b)):
        for r_on in (False, True):
            tr = simulate_operational(cfg, bearish_map, bars_by_key, candidates_by_slot, regime_filter=r_on, preselected=pre)
            s = summarize_trades(tr)
            lbl = "필터 ON " if r_on else "필터 OFF"
            print(f"[{cfg.name} | {lbl}] 라운드={s['rounds']}, 승률={s['win_rate']:.1f}%, 평균={s['avg_pnl']:+.2f}%, PF={s['pf']:.2f}, 총수익={s['total_ret']:+.2f}%, MDD={s['mdd']:.2f}%")

    # 3. B Walk-Forward
    print("\n=== [3] 새 재생기 B Walk-Forward ===")
    train_end = dt.date(2026, 10, 15)
    val_start = dt.date(2026, 10, 16)
    for tt, tb in ((1.5, 5), (2.0, 10), (2.5, 10)):
        c = StrategyConfig(
            name=f"B_tt{tt}_tb{tb}",
            w_change=0.55, w_value=0.20, w_turnover=0.25, use_log_value=True, max_market_cap=3_000_000_000_000,
            pivot_window=20, pivot_right_window=6, entry_min_bars=27,
            entry_stages=((0.0, 60.0), (0.5, 40.0)),
            exit_stages=((1.5, 40.0), (3.0, 50.0)),
            trailing_start_t=tt, trailing_bar_count=tb, target_price_base="initial",
        )
        s_tr = summarize_trades(simulate_operational(c, bearish_map, bars_by_key, candidates_by_slot, date_max=train_end, preselected=pre_b))
        s_val = summarize_trades(simulate_operational(c, bearish_map, bars_by_key, candidates_by_slot, date_min=val_start, preselected=pre_b))
        print(f"   {c.name} | 학습: {s_tr['rounds']}건 승률{s_tr['win_rate']:.1f}% PF={s_tr['pf']:.2f} {s_tr['total_ret']:+.2f}% | 검증: {s_val['rounds']}건 승률{s_val['win_rate']:.1f}% PF={s_val['pf']:.2f} {s_val['total_ret']:+.2f}% MDD={s_val['mdd']:.2f}%")


if __name__ == "__main__":
    main()
