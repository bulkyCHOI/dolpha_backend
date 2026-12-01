#!/usr/bin/env python3
"""profit_loss가 비어 있는 FILLED SELL TradeEntry를 같은 포지션의 평균 매수가로 보정한다.

기본은 dry-run이며, --apply 옵션을 줄 때만 DB에 저장한다.
계산 후 종목·라운드별 TradeEntry.profit_loss 합계와 TradingSummary.total_profit_loss를 비교 출력한다.
"""
from __future__ import annotations

import argparse
import os
import sys
from decimal import Decimal
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "dolpha.settings")

import django  # noqa: E402

django.setup()

from django.db import transaction  # noqa: E402
from myweb.models import TradeEntry, TradingSummary  # noqa: E402


def _avg_buy_price_for_sell(sell_entry: TradeEntry) -> float | None:
    """해당 SELL 엔트리와 같은 포지션(라운드)의 평균 매수가를 계산한다."""
    if sell_entry.trading_summary_id:
        buys = TradeEntry.objects.filter(
            trading_summary_id=sell_entry.trading_summary_id,
            trade_type="BUY",
            status__in=["FILLED", "CANCELLED"],
            filled_quantity__gt=0,
        )
    else:
        qs = TradeEntry.objects.filter(
            user=sell_entry.user,
            trading_config=sell_entry.trading_config,
            stock_code=sell_entry.stock_code,
            trade_type="BUY",
            status__in=["FILLED", "CANCELLED"],
            filled_quantity__gt=0,
        )
        if sell_entry.ordered_at:
            qs = qs.filter(ordered_at__lte=sell_entry.ordered_at)
        buys = qs

    total_qty = sum(b.filled_quantity for b in buys)
    if total_qty <= 0:
        return None
    total_amt = sum(float(b.filled_amount) for b in buys)
    return total_amt / total_qty if total_amt > 0 else None


def backfill_sell_profit_loss(apply: bool = False) -> dict:
    """profit_loss가 비어 있는 FILLED SELL(filled_quantity>0)을 보정한다."""
    targets = list(
        TradeEntry.objects.filter(
            trade_type="SELL",
            status="FILLED",
            filled_quantity__gt=0,
            profit_loss__isnull=True,
        )
        .select_related("trading_summary", "trading_config", "user")
        .order_by("id")
    )

    print(f"대상 건수: {len(targets)}건 (모드: {'APPLY' if apply else 'DRY-RUN'})")
    calculated: dict[int, tuple[Decimal, float]] = {}
    affected_summaries: dict[int, TradingSummary] = {}

    for entry in targets:
        avg_buy = _avg_buy_price_for_sell(entry)
        if not avg_buy:
            print(
                f"  [SKIP] id={entry.id} {entry.stock_name}({entry.stock_code}) "
                f"qty={entry.filled_quantity} — 평균 매수가 산출 불가"
            )
            continue

        sold_amount = float(entry.filled_amount) or (
            float(entry.filled_price) * entry.filled_quantity
        )
        cost = avg_buy * entry.filled_quantity
        pl = sold_amount - cost
        pl_pct = (pl / cost * 100.0) if cost > 0 else 0.0
        pl_dec = Decimal(str(round(pl, 2)))

        calculated[entry.id] = (pl_dec, pl_pct)
        if entry.trading_summary_id and entry.trading_summary:
            affected_summaries[entry.trading_summary_id] = entry.trading_summary

        print(
            f"  [CALC] id={entry.id} {entry.stock_name}({entry.stock_code}) "
            f"summary_id={entry.trading_summary_id} qty={entry.filled_quantity} "
            f"avg_buy={avg_buy:,.2f} sold_amt={sold_amount:,.0f} "
            f"-> profit_loss={pl_dec:+,.2f} ({pl_pct:+.2f}%)"
        )

    if apply and calculated:
        with transaction.atomic():
            for entry in targets:
                if entry.id not in calculated:
                    continue
                pl_dec, pl_pct = calculated[entry.id]
                entry.profit_loss = pl_dec
                entry.profit_loss_percent = pl_pct
                entry.save(update_fields=["profit_loss", "profit_loss_percent"])
        print(f"DB 반영 완료: {len(calculated)}건 업데이트")

    # 종목·라운드별 검증
    diffs = []
    if affected_summaries:
        print("\n[검증] 종목·라운드별 TradeEntry.profit_loss 합계 vs TradingSummary.total_profit_loss:")
        for summary_id, summary in sorted(affected_summaries.items()):
            sells = TradeEntry.objects.filter(
                trading_summary_id=summary_id,
                trade_type="SELL",
                status="FILLED",
                filled_quantity__gt=0,
            )
            entry_sum = 0.0
            for s in sells:
                if s.id in calculated:
                    entry_sum += float(calculated[s.id][0])
                elif s.profit_loss is not None:
                    entry_sum += float(s.profit_loss)
            summary_pl = float(summary.total_profit_loss or 0)
            diff = round(entry_sum - summary_pl, 2)
            diffs.append((summary_id, summary.stock_name, summary.stock_code, entry_sum, summary_pl, diff))
            print(
                f"  summary_id={summary_id} {summary.stock_name}({summary.stock_code}) "
                f"entries_sum={entry_sum:+,.2f} vs summary={summary_pl:+,.2f} (차이={diff:+,.2f})"
            )

    return {
        "target_count": len(targets),
        "calculated_count": len(calculated),
        "diffs": diffs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="빈 SELL TradeEntry.profit_loss 보정")
    parser.add_argument("--apply", action="store_true", help="실제 DB에 반영 (기본: dry-run)")
    args = parser.parse_args()
    backfill_sell_profit_loss(apply=args.apply)


if __name__ == "__main__":
    main()
