"""스케줄러 가로채기 재발 방지 회귀 테스트 (운영 DB·/tmp 락을 건드리지 않는다)."""

import os
import tempfile
from datetime import datetime, timedelta
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings
from pytz import timezone as pytz_tz

from myweb import scheduler_health
from myweb.apps import should_start_scheduler

PROD = "/prod/backend"
PROD_ENV = {"DOLPHA_PRODUCTION_DIR": PROD}
KST = pytz_tz("Asia/Seoul")


@override_settings(SCHEDULER_DEFAULT=True)
class SchedulerWhitelistTests(SimpleTestCase):
    def _check(self, argv, env=None, base_dir=PROD):
        return should_start_scheduler(argv=argv, environ={**PROD_ENV, **(env or {})}, base_dir=base_dir)

    def test_custom_management_commands_never_start(self):
        # 12/15 사고 경로: 다른 작업공간의 커스텀 명령이 스케줄러 락을 가로챘다
        for cmd in ("theme_surge_shadow_report", "theme_surge_diagnose", "scheduler_healthcheck", "shell"):
            self.assertFalse(self._check(["manage.py", cmd], {"RUN_MAIN": "true"}), cmd)

    def test_unknown_executables_and_scripts_never_start(self):
        self.assertFalse(self._check(["python", "-c", "x"]))
        self.assertFalse(self._check(["data_trigger.py"]))
        self.assertFalse(self._check([]))

    def test_test_runner_never_starts_even_with_explicit_flag(self):
        self.assertFalse(self._check(["manage.py", "test"], {"DOLPHA_SCHEDULER": "1"}))
        self.assertFalse(self._check(["pytest"], {"DOLPHA_SCHEDULER": "1"}))

    def test_runserver_reloader_parent_does_not_start(self):
        self.assertFalse(self._check(["manage.py", "runserver", "0.0.0.0:8000"]))
        self.assertTrue(self._check(["manage.py", "runserver", "0.0.0.0:8000"], {"RUN_MAIN": "true"}))

    def test_non_production_workspace_is_refused(self):
        argv = ["manage.py", "runserver", "--noreload"]
        self.assertFalse(self._check(argv, base_dir="/orca/workspaces/backend/skipjack"))

    def test_explicit_env_override(self):
        argv = ["manage.py", "runserver", "--noreload"]
        self.assertTrue(self._check(argv, {"DOLPHA_SCHEDULER": "1"}, base_dir="/elsewhere"))
        self.assertTrue(self._check(["manage.py", "custom_cmd"], {"DOLPHA_SCHEDULER": "1"}))
        self.assertFalse(self._check(argv, {"DOLPHA_SCHEDULER": "0"}))

    def test_current_test_process_never_starts(self):
        self.assertFalse(should_start_scheduler())


class SchedulerHealthEvaluateTests(SimpleTestCase):
    def _now(self, h, m):
        return KST.localize(datetime(2026, 12, 28, h, m, 0))

    def _fresh(self, now):
        return {job: now - timedelta(minutes=1) for job in scheduler_health.MONITORED_JOB_IDS}

    def test_healthy(self):
        now = self._now(10, 30)
        self.assertTrue(scheduler_health.evaluate(now, True, self._fresh(now)).is_ok)

    def test_no_lock_holder_alerts(self):
        now = self._now(10, 30)
        result = scheduler_health.evaluate(now, False, self._fresh(now))
        self.assertFalse(result.is_ok)
        self.assertIn("락 보유 프로세스 없음", result.problems[0])

    def test_stale_job_alerts(self):
        now = self._now(10, 30)
        runs = {**self._fresh(now), "theme_surge_scan": now - timedelta(minutes=12)}
        result = scheduler_health.evaluate(now, True, runs, lock_holder="123 /prod")
        self.assertTrue(any("theme_surge_scan" in p for p in result.problems))
        self.assertTrue(any("123 /prod" in p for p in result.problems))

    def test_missing_today_run_alerts(self):
        now = self._now(10, 30)
        yesterday = now - timedelta(days=1)
        runs = {job: yesterday for job in scheduler_health.MONITORED_JOB_IDS}
        result = scheduler_health.evaluate(now, True, runs)
        self.assertEqual(len(result.problems), 2)

    def test_grace_period_after_open(self):
        now = self._now(9, 5)
        self.assertTrue(scheduler_health.evaluate(now, True, {}).is_ok)
        self.assertFalse(scheduler_health.evaluate(now, False, {}).is_ok)


class SchedulerHealthLockAndStateTests(SimpleTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock_path = os.path.join(self.tmp.name, "lock")
        self.state_path = os.path.join(self.tmp.name, "state.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_is_lock_held_detects_holder(self):
        from myweb import tasks

        self.assertFalse(scheduler_health.is_lock_held(self.lock_path))
        with patch.dict(os.environ, {"DOLPHA_SCHEDULER_LOCK_PATH": self.lock_path}):
            self.assertTrue(tasks.acquire_scheduler_lock())
            try:
                # 다른 fd에서의 flock 시도는 같은 프로세스라도 실패한다
                self.assertTrue(scheduler_health.is_lock_held(self.lock_path))
                self.assertIn(os.getcwd(), scheduler_health.read_lock_holder(self.lock_path))
            finally:
                tasks.release_scheduler_lock()
        self.assertFalse(scheduler_health.is_lock_held(self.lock_path))

    def test_alert_cooldown(self):
        now = KST.localize(datetime(2026, 12, 28, 10, 0))
        result = scheduler_health.HealthResult(problems=("theme_surge_scan: 마지막 실행 09:48:50 (11분 전)",))
        self.assertTrue(scheduler_health.should_send_alert(self.state_path, now, result))
        scheduler_health.record_alert(self.state_path, now, result)
        later = scheduler_health.HealthResult(problems=("theme_surge_scan: 마지막 실행 09:48:50 (16분 전)",))
        self.assertFalse(scheduler_health.should_send_alert(self.state_path, now + timedelta(minutes=5), later))
        self.assertTrue(scheduler_health.should_send_alert(self.state_path, now + timedelta(minutes=31), later))
        other = scheduler_health.HealthResult(problems=("스케줄러 락 보유 프로세스 없음 (스케줄러 미가동)",))
        self.assertTrue(scheduler_health.should_send_alert(self.state_path, now + timedelta(minutes=5), other))
        scheduler_health.clear_alert_state(self.state_path)
        self.assertFalse(os.path.exists(self.state_path))
