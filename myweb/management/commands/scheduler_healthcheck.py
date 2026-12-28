"""스케줄러 독립 헬스체크 명령 — launchd/cron에서 5분마다 실행한다.

이 명령 자체는 스케줄러를 시작하지 않는다(myweb.apps.should_start_scheduler 화이트리스트 밖).
"""

import os
import socket

from django.core.management.base import BaseCommand
from django.utils import timezone

from myweb import scheduler_health
from myweb.tasks import _get_lock_path

DEFAULT_STATE_PATH = "/tmp/dolpha_scheduler_health.json"


class Command(BaseCommand):
    help = "장 시간대 스케줄러 락/주요 잡 마지막 실행을 점검하고 이상 시 텔레그램 경보를 보낸다."

    def add_arguments(self, parser):
        parser.add_argument("--force", action="store_true", help="장 시간 여부와 무관하게 점검")
        parser.add_argument("--dry-run", action="store_true", help="경보를 보내지 않고 결과만 출력")

    def handle(self, *args, **options):
        from dolpha.trading_engine import TradingEngine

        if not options["force"] and not TradingEngine.is_market_open():
            self.stdout.write("장 시간 아님 — 점검 생략")
            return

        now = timezone.localtime(timezone.now())
        lock_path = _get_lock_path()
        try:
            last_runs = {
                job_id: timezone.localtime(ts)
                for job_id, ts in scheduler_health.fetch_last_runs().items()
                if ts is not None
            }
            db_problem = None
        except Exception as e:  # DB 장애도 경보 대상
            last_runs = {}
            db_problem = f"실행 이력 조회 실패: {e}"

        result = scheduler_health.evaluate(
            now=now,
            lock_held=scheduler_health.is_lock_held(lock_path),
            last_runs=last_runs,
            lock_holder=scheduler_health.read_lock_holder(lock_path),
        )
        if db_problem:
            result = scheduler_health.HealthResult(problems=result.problems + (db_problem,))

        state_path = os.environ.get("DOLPHA_SCHEDULER_HEALTH_STATE", DEFAULT_STATE_PATH)
        if result.is_ok:
            scheduler_health.clear_alert_state(state_path)
            self.stdout.write("정상")
            return

        message = scheduler_health.format_alert(now, result, socket.gethostname())
        self.stdout.write(message)
        if options["dry_run"] or not scheduler_health.should_send_alert(state_path, now, result):
            return

        from dolpha.telegram_notifier import send_message_sync

        if send_message_sync(message):
            scheduler_health.record_alert(state_path, now, result)
        else:
            self.stderr.write("텔레그램 경보 전송 실패(알림 비활성 또는 네트워크 오류)")
