"""국내 상장 ETF 목록·메타·일봉 수집 (FDR + pykrx, KIS 호출 없음).

사용법:
    python manage.py etf_collect --dry-run --codes 069500 360750   # DB 쓰기 없이 조회만
    python manage.py etf_collect --start 2019-01-01                  # 초기 백필
    python manage.py etf_collect --days 10                           # 최근 증분
"""

from __future__ import annotations

import datetime as dt

from django.core.management.base import BaseCommand, CommandError

from dolpha.etf.collector import DEFAULT_SLEEP_SEC, collect_etfs

DEFAULT_DAYS = 10


class Command(BaseCommand):
    help = "국내 상장 ETF 목록·메타·일봉을 수집해 Company(market=ETF)/EtfMeta/StockOHLCV에 저장"

    def add_arguments(self, parser):
        parser.add_argument("--start", help="시작일 YYYY-MM-DD (지정 시 --days 무시)")
        parser.add_argument("--end", help="종료일 YYYY-MM-DD (기본 오늘)")
        parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="최근 N일(달력일)")
        parser.add_argument("--codes", nargs="*", help="특정 ETF 코드만")
        parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP_SEC)
        parser.add_argument("--dry-run", action="store_true", help="DB에 쓰지 않고 조회만")

    def handle(self, *args, **opts):
        end = _parse(opts["end"]) if opts["end"] else dt.date.today()
        start = _parse(opts["start"]) if opts["start"] else end - dt.timedelta(days=opts["days"])
        if start > end:
            raise CommandError("시작일이 종료일보다 늦습니다")
        result = collect_etfs(
            start, end, codes=opts["codes"], dry_run=opts["dry_run"],
            sleep_sec=opts["sleep"], log=self.stdout.write,
        )
        self.stdout.write(self.style.SUCCESS(f"완료: {result}"))


def _parse(raw: str) -> dt.date:
    try:
        return dt.date.fromisoformat(raw)
    except ValueError as exc:
        raise CommandError(f"날짜 형식 오류: {raw}") from exc
