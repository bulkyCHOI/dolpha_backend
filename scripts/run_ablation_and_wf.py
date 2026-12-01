"""게이트 반영 재현, Ablation(기여도) 분석, A 개선 후보 Walk-Forward 검증."""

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

from myweb.models import ThemeLeaderCandidate  # noqa: E402
from scripts.backtest_theme_surge_ab import StrategyConfig, load_all_data, select_leaders_for_config, summarize_trades  # noqa: E402
from scripts.run_operational_backtest import simulate_operational  # noqa: E402

KST = pytz.timezone("Asia/Seoul")


def apply_gates(
    trades,
    max_entry_time: dt.time = dt.time(14, 30),
    max_daily_losses: int = 2,
    circuit_breaker_dd_pct: float = 2.0,
):
    """운영 게이트(진입 마감 시각, 일일 손절 상한, 서킷브레이커) 적용."""
    filtered = []
    by_day = defaultdict(list)
    for t in sorted(trades, key=lambda x: x.entry_time):
        by_day[t.date].append(t)

    for d in sorted(by_day.keys()):
        day_losses = 0
        day_pnl = 0.0
        for t in by_day[d]:
            if t.entry_time.time() > max_entry_time:
                continue
            if day_losses >= max_daily_losses:
                continue
            if day_pnl <= -circuit_breaker_dd_pct:
                continue
            filtered.append(t)
            day_pnl += t.net_pnl_pct * 0.20
            if t.net_pnl_pct < 0:
                day_losses += 1
    return filtered


def main():
    bearish_map, bars_by_key, candidates_by_slot = load_all_data()
    d_min, d_max = dt.date(2026, 8, 25), dt.date(2026, 11, 19)

    sel_qs = ThemeLeaderCandidate.objects.filter(
        date__gte=d_min, date__lte=d_max, is_selected=True
    ).order_by("date", "slot_time", "rank_in_theme").values("date", "slot_time", "stock_code", "stock_name")

    pre_is_sel_all = {}
    pre_is_sel_cap5 = {}
    day_cnt = defaultdict(int)
    for r in sel_qs:
        k = (r["date"], r["stock_code"])
        if k not in pre_is_sel_all:
            pre_is_sel_all[k] = (r["slot_time"], r["stock_name"] or r["stock_code"])
        if k not in pre_is_sel_cap5 and day_cnt[r["date"]] < 5:
            pre_is_sel_cap5[k] = (r["slot_time"], r["stock_name"] or r["stock_code"])
            day_cnt[r["date"]] += 1

    cfg_a = StrategyConfig(
        name="A", w_change=0.3, w_value=0.7, w_turnover=0.0, use_log_value=False, max_market_cap=0,
        pivot_window=20, pivot_right_window=20, entry_min_bars=35,
        entry_stages=((0.0, 100.0),), exit_stages=((1.5, 25.0), (3.0, 35.0), (4.5, 20.0)),
        trailing_start_t=1.5, trailing_bar_count=3, target_price_base="avg",
    )
    pre_all = select_leaders_for_config(cfg_a, candidates_by_slot)

    print("\n=== [1] 게이트 반영 재현 (8/25~11/19) ===")
    tr_base = simulate_operational(cfg_a, bearish_map, bars_by_key, candidates_by_slot, d_min, d_max, regime_filter=True, preselected=pre_is_sel_cap5)
    tr_gated = apply_gates(tr_base, max_entry_time=dt.time(14, 30), max_daily_losses=2, circuit_breaker_dd_pct=2.0)
    s_g = summarize_trades(tr_gated)
    print(f"게이트 반영(필터ON+is_sel+일5+14:30+일2손절): 라운드={s_g['rounds']}, 승률={s_g['win_rate']:.1f}%, PF={s_g['pf']:.2f}, 총수익={s_g['total_ret']:+.2f}%, MDD={s_g['mdd']:.2f}%")

    print("\n=== [2] Ablation (기여도 분석: 하락장/비하락장 분리) ===")
    cases = [
        ("0. 전체 후보 (거르기 없음)", pre_all, False, False),
        ("1. + is_selected=True", pre_is_sel_all, False, False),
        ("2. + 일 5종목 상한", pre_is_sel_cap5, False, False),
        ("3. + 시장국면 필터 ON", pre_is_sel_cap5, True, False),
        ("4. + 운영 게이트(14:30/일2손절)", pre_is_sel_cap5, True, True),
    ]
    for label, pre, r_on, g_on in cases:
        tr = simulate_operational(cfg_a, bearish_map, bars_by_key, candidates_by_slot, d_min, d_max, regime_filter=r_on, preselected=pre)
        if g_on:
            tr = apply_gates(tr)
        s = summarize_trades(tr)
        s_bear = summarize_trades([t for t in tr if t.is_bearish])
        s_bull = summarize_trades([t for t in tr if not t.is_bearish])
        print(f"{label:30s} | 전체: {s['rounds']:3d}건 승률{s['win_rate']:4.1f}% PF={s['pf']:.2f} {s['total_ret']:+6.2f}% MDD={s['mdd']:5.2f}% "
              f"| 비하락: {s_bull['rounds']:3d}건 PF={s_bull['pf']:.2f} {s_bull['total_ret']:+6.2f}% | 하락: {s_bear['rounds']:3d}건 PF={s_bear['pf']:.2f}")

    print("\n=== [3] A 개선 후보 Walk-Forward (학습 ~10/15, 검증 10/16~) ===")
    train_end, val_start = dt.date(2026, 10, 15), dt.date(2026, 10, 16)
    for cap in (3, 5):
        pre_cap = {}
        dc = defaultdict(int)
        for r in sel_qs:
            k = (r["date"], r["stock_code"])
            if k not in pre_cap and dc[r["date"]] < cap:
                pre_cap[k] = (r["slot_time"], r["stock_name"] or r["stock_code"])
                dc[r["date"]] += 1
        for tt, tb in ((1.5, 3), (1.5, 5), (2.0, 5)):
            c = StrategyConfig(
                name=f"A_cap{cap}_tt{tt}_tb{tb}", w_change=0.3, w_value=0.7, w_turnover=0.0, use_log_value=False, max_market_cap=0,
                pivot_window=20, pivot_right_window=20, entry_min_bars=35,
                entry_stages=((0.0, 100.0),), exit_stages=((1.5, 25.0), (3.0, 35.0), (4.5, 20.0)),
                trailing_start_t=tt, trailing_bar_count=tb, target_price_base="avg",
            )
            tr_tr = apply_gates(simulate_operational(c, bearish_map, bars_by_key, candidates_by_slot, d_min, train_end, regime_filter=True, preselected=pre_cap))
            tr_va = apply_gates(simulate_operational(c, bearish_map, bars_by_key, candidates_by_slot, val_start, d_max, regime_filter=True, preselected=pre_cap))
            st, sv = summarize_trades(tr_tr), summarize_trades(tr_va)
            print(f"   {c.name:18s} | 학습: {st['rounds']:2d}건 승률{st['win_rate']:4.1f}% PF={st['pf']:.2f} {st['total_ret']:+6.2f}% "
                  f"| 검증: {sv['rounds']:2d}건 승률{sv['win_rate']:4.1f}% PF={sv['pf']:.2f} {sv['total_ret']:+6.2f}% MDD={sv['mdd']:4.2f}%")


if __name__ == "__main__":
    main()
