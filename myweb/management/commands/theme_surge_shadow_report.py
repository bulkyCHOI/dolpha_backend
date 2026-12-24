"""급등테마주 개선안 ①~③ 섀도 성과 집계 (gate_flags["shadow_rules"] 기록분).

  · 규칙별로 '차단했을' 패턴 신호 수 (종목·일자·전고점별 1건으로 중복 제거)
  · 실제 진입 라운드 중 규칙별 차단 대상 vs 통과 라운드의 손익
  · ② 가상 크기(1차 100% · 위험 0.4%) 기준 손익 vs 실제 손익

사용법:
    python manage.py theme_surge_shadow_report                       # 최근 30일
    python manage.py theme_surge_shadow_report --since 2027-01-02 --until 2027-01-31
    python manage.py theme_surge_shadow_report --days 60 --user alice --cost 0.23
"""

from __future__ import annotations

import datetime as dt
import statistics
from collections import Counter
from dataclasses import dataclass

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone as tz

from dolpha.theme_surge.shadow_rules import FLAGS_KEY, SHADOW_RULE_KEYS
from myweb.management.commands.theme_surge_holding_analysis import Round, build_rounds
from myweb.management.commands.theme_surge_performance import (
    DEFAULT_COST_PCT,
    STRATEGY_TYPE,
    _executed_signal,
)
from myweb.models import ThemeEntrySignal, TradeEntry, User

RULE_LABELS = {
    "stop_distance": "① 손절폭 > 3%",
    "chase": "① 추격 > 1%",
    "time_window": "③ 09:30~11:00",
}


@dataclass(frozen=True)
class ShadowRound:
    """섀도 기록이 붙은 실제 라운드."""

    pnl_pct: float
    actual_pnl: float              # 원, 세전
    virtual_pnl: float | None      # ② 가상 수량 기준 원, 세전
    virtual_amount: float | None
    actual_amount: float
    would_block: tuple[str, ...]


def count_blocked_signals(signals) -> dict:
    """패턴 신호(눌림+돌파)를 종목·일자·전고점 단위로 중복 제거해 규칙별 차단 수를 센다."""
    seen: set[tuple] = set()
    counts: Counter = Counter()
    total = any_block = 0
    for sig in signals:
        flags = (sig.gate_flags or {}).get(FLAGS_KEY)
        if not flags or "would_block" not in flags:
            continue
        key = (sig.user_id, sig.date, sig.stock_code, sig.prev_high)
        if key in seen:
            continue
        seen.add(key)
        total += 1
        blocked = flags["would_block"]
        counts.update(blocked)
        any_block += bool(blocked)
    return {"total": total, "any": any_block, **{k: counts[k] for k in SHADOW_RULE_KEYS}}


def to_shadow_round(r: Round, sig: ThemeEntrySignal | None) -> ShadowRound | None:
    flags = ((sig.gate_flags or {}) if sig else {}).get(FLAGS_KEY)
    if not flags or "would_block" not in flags:
        return None
    per_share = r.exit_vwap - r.entry_vwap
    qty = (flags.get("sizing") or {}).get("qty")
    return ShadowRound(
        pnl_pct=r.realized_pct,
        actual_pnl=per_share * r.sell_qty,
        virtual_pnl=per_share * qty if qty is not None else None,
        virtual_amount=qty * r.entry_vwap if qty is not None else None,
        actual_amount=r.buy_amount,
        would_block=tuple(flags["would_block"]),
    )


def stats_line(rows: list[ShadowRound], cost: float) -> dict | None:
    if not rows:
        return None
    pnl = [r.pnl_pct for r in rows]
    return {
        "n": len(rows),
        "avg_pct": statistics.mean(pnl),
        "net_pct": statistics.mean(pnl) - cost,
        "win_rate": sum(p > 0 for p in pnl) / len(rows) * 100.0,
        "pnl_sum": sum(r.actual_pnl for r in rows),
    }


def summarize_rounds(rows: list[ShadowRound], cost: float) -> dict:
    """규칙별 차단 대상/통과 라운드 성과와 ② 가상 크기 손익."""
    by_rule = {
        k: {
            "blocked": stats_line([r for r in rows if k in r.would_block], cost),
            "passed": stats_line([r for r in rows if k not in r.would_block], cost),
        }
        for k in SHADOW_RULE_KEYS
    }
    sized = [r for r in rows if r.virtual_pnl is not None]
    return {
        "all": stats_line(rows, cost),
        "any_blocked": stats_line([r for r in rows if r.would_block], cost),
        "all_passed": stats_line([r for r in rows if not r.would_block], cost),
        "by_rule": by_rule,
        "sizing": {
            "n": len(sized),
            "actual_pnl": sum(r.actual_pnl for r in sized),
            "virtual_pnl": sum(r.virtual_pnl for r in sized),
            "actual_amount": sum(r.actual_amount for r in sized),
            "virtual_amount": sum(r.virtual_amount for r in sized),
        },
    }


def _parse_date(value: str | None) -> dt.date | None:
    if not value:
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError as e:
        raise CommandError(f"날짜 형식 오류(YYYY-MM-DD): {value}") from e


class Command(BaseCommand):
    help = "급등테마주 개선안 ①~③ 섀도 성과 집계"

    def add_arguments(self, parser):
        parser.add_argument("--days", type=int, default=30, help="최근 N일 (--since 없을 때), 기본 30")
        parser.add_argument("--since", type=str, default=None, help="시작일 YYYY-MM-DD (포함)")
        parser.add_argument("--until", type=str, default=None, help="종료일 YYYY-MM-DD (포함)")
        parser.add_argument("--user", type=str, default=None, help="특정 유저만 (username)")
        parser.add_argument("--cost", type=float, default=DEFAULT_COST_PCT, help="왕복 비용(%%)")

    def handle(self, *args, **options) -> None:
        since_d = _parse_date(options["since"]) or (tz.localdate() - dt.timedelta(days=options["days"]))
        until_d = _parse_date(options["until"]) or tz.localdate()
        if since_d > until_d:
            raise CommandError("--since 가 --until 보다 늦음")
        cost = options["cost"]

        signals = ThemeEntrySignal.objects.filter(
            date__gte=since_d, date__lte=until_d, has_pullback=True, has_breakout=True,
        ).order_by("checked_at")
        trades = TradeEntry.objects.filter(
            trading_config__strategy_type=STRATEGY_TYPE,
            trade_type__in=("BUY", "SELL"), filled_quantity__gt=0,
            created_at__date__gte=since_d, created_at__date__lte=until_d,
        ).exclude(entry_type="LEDGER_ADJUSTMENT").select_related("user")
        if options["user"]:
            user = User.objects.filter(username=options["user"]).first()
            if user is None:
                raise CommandError(f"사용자 '{options['user']}' 없음")
            signals, trades = signals.filter(user=user), trades.filter(user=user)

        out = self.stdout.write
        out(f"\n=== 급등테마주 섀도 규칙 ①~③ ({since_d} ~ {until_d}, 비용 {cost:g}%) ===")

        counts = count_blocked_signals(signals)
        out(f"\n[신호] 패턴 신호(종목·일자·전고점 중복 제거, 섀도 기록분) {counts['total']}건")
        for k in SHADOW_RULE_KEYS:
            out(f"   {RULE_LABELS[k]:16s} 차단했을 신호 {counts[k]:4d}건")
        out(f"   {'하나라도 해당':16s} 차단했을 신호 {counts['any']:4d}건")

        rounds, _ = build_rounds(trades)
        rows = [sr for r in rounds if (sr := to_shadow_round(r, _executed_signal(r)))]
        summary = summarize_rounds(rows, cost)
        out(f"\n[라운드] 섀도 기록이 붙은 완결 라운드 {len(rows)}건")
        self._line("전체", summary["all"])
        self._line("모두 통과", summary["all_passed"])
        self._line("하나라도 차단 대상", summary["any_blocked"])
        for k in SHADOW_RULE_KEYS:
            self._line(f"{RULE_LABELS[k]} 차단 대상", summary["by_rule"][k]["blocked"])
            self._line(f"{RULE_LABELS[k]} 통과", summary["by_rule"][k]["passed"])

        s = summary["sizing"]
        out(f"\n[② 가상 크기: 1차 100% · 위험 0.4%] 라운드 {s['n']}건")
        out(f"   실제  투입 {s['actual_amount']:>15,.0f}원  손익 {s['actual_pnl']:>+13,.0f}원")
        out(f"   가상  투입 {s['virtual_amount']:>15,.0f}원  손익 {s['virtual_pnl']:>+13,.0f}원")

    def _line(self, label: str, st: dict | None) -> None:
        if st is None:
            self.stdout.write(f"   {label:26s} 표본 없음")
            return
        self.stdout.write(
            f"   {label:26s} n={st['n']:3d}  세전 {st['avg_pct']:+.2f}%  순 {st['net_pct']:+.2f}%"
            f"  승률 {st['win_rate']:3.0f}%  손익합 {st['pnl_sum']:+,.0f}원"
        )
