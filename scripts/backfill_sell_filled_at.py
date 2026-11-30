"""
기존 DB에서 status='FILLED', filled_quantity > 0 이지만 filled_at 이 NULL 인
TradeEntry 의 filled_at 을 ordered_at 또는 created_at 으로 보정하는 스크립트.

기본값은 --dry-run (실제 DB 쓰기 없음). --apply 를 명시해야만 반영된다.
"""
import argparse
import os
import sys
import django

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "dolpha.settings")
django.setup()

from myweb.models import TradeEntry


def main():
    parser = argparse.ArgumentParser(description="Backfill missing filled_at on FILLED TradeEntry")
    parser.add_argument("--apply", action="store_true", help="실제 DB에 반영 (미지정 시 dry-run)")
    args = parser.parse_args()

    qs = TradeEntry.objects.filter(
        status="FILLED",
        filled_quantity__gt=0,
        filled_at__isnull=True,
    ).order_by("id")

    total = qs.count()
    print(f"[{'APPLY' if args.apply else 'DRY-RUN'}] 대상 건수: {total}")
    for entry in qs:
        target_dt = entry.ordered_at or entry.created_at
        print(
            f"  id={entry.id} type={entry.trade_type} code={entry.stock_code} "
            f"qty={entry.filled_quantity} -> filled_at={target_dt}"
        )
        if args.apply:
            entry.filled_at = target_dt
            entry.save(update_fields=["filled_at"])


if __name__ == "__main__":
    main()
