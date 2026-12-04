import logging
import os
import tempfile
from datetime import datetime
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase, override_settings

from myweb.apps import should_start_scheduler
from myweb import tasks


class SchedulerLifecycleTests(SimpleTestCase):
    def setUp(self):
        tasks.shutdown_scheduler()

    def tearDown(self):
        tasks.shutdown_scheduler()

    @override_settings(SCHEDULER_DEFAULT=True)
    def test_should_start_scheduler_runserver_and_management_commands(self):
        self.assertFalse(should_start_scheduler(argv=["manage.py", "runserver"], environ={}))
        self.assertTrue(
            should_start_scheduler(argv=["manage.py", "runserver"], environ={"RUN_MAIN": "true"})
        )
        self.assertTrue(
            should_start_scheduler(argv=["manage.py", "runserver", "--noreload"], environ={})
        )
        self.assertFalse(should_start_scheduler(argv=["manage.py", "test"], environ={"RUN_MAIN": "true"}))
        self.assertFalse(should_start_scheduler(argv=["manage.py", "migrate"], environ={}))
        self.assertTrue(should_start_scheduler(argv=["gunicorn", "dolpha.wsgi:application"], environ={}))

    @override_settings(SCHEDULER_DEFAULT=False)
    def test_should_start_scheduler_disabled_by_setting(self):
        self.assertFalse(
            should_start_scheduler(argv=["manage.py", "runserver"], environ={"RUN_MAIN": "true"})
        )

    def test_start_skips_if_already_running_and_replaces_shutdown_scheduler(self):
        fake_first = MagicMock()
        fake_first.running = True
        fake_first.get_jobs.return_value = []

        fake_second = MagicMock()
        fake_second.running = True
        fake_second.get_jobs.return_value = []

        with patch("myweb.tasks.acquire_scheduler_lock", return_value=True), patch(
            "myweb.tasks.BackgroundScheduler", side_effect=[fake_first, fake_second]
        ), patch(
            "myweb.tasks.DjangoJobStore"
        ), patch("myweb.tasks.register_events"), patch(
            "myweb.tasks.run_catchup_pipeline_if_needed"
        ), patch("myweb.tasks._start_sleep_watchdog"):
            s1 = tasks.start()
            self.assertIs(s1, fake_first)
            # 이미 running이면 중복 시작하지 않음
            s1_again = tasks.start()
            self.assertIs(s1_again, fake_first)
            self.assertEqual(fake_first.start.call_count, 1)

            # 기존 스케줄러가 shutdown되면 재사용하지 않고 새 인스턴스 생성
            fake_first.running = False
            s2 = tasks.start()
            self.assertIs(s2, fake_second)
            self.assertEqual(fake_second.start.call_count, 1)

    def test_shutdown_error_log_handler_stops_scheduler_without_crash_loop(self):
        fake_scheduler = MagicMock()
        fake_scheduler.running = True
        tasks._current_scheduler = fake_scheduler

        handler = tasks._ShutdownErrorLogHandler()
        ap_logger = logging.getLogger("apscheduler.scheduler")
        ap_logger.addHandler(handler)
        try:
            with self.assertLogs("myweb.scheduler", level="ERROR") as cm:
                ap_logger.error("Error submitting job: cannot schedule new futures after shutdown")
            self.assertTrue(any("Executor 셧다운 상태 감지" in line for line in cm.output))
            fake_scheduler.shutdown.assert_called_once_with(wait=False)
            self.assertIsNone(tasks._current_scheduler)
        finally:
            ap_logger.removeHandler(handler)

    def test_get_scheduler_status_returns_jobs_and_next_run_time(self):
        self.assertEqual(tasks.get_scheduler_status(), {"running": False, "jobs": []})

        fake_job = MagicMock()
        fake_job.id = "theme_surge_scan"
        fake_job.next_run_time = datetime(2026, 12, 4, 16, 25, 0)

        fake_scheduler = MagicMock()
        fake_scheduler.running = True
        fake_scheduler.get_jobs.return_value = [fake_job]
        tasks._current_scheduler = fake_scheduler

        status = tasks.get_scheduler_status()
        self.assertTrue(status["running"])
        self.assertEqual(
            status["jobs"],
            [{"id": "theme_surge_scan", "next_run_time": "2026-12-04T16:25:00"}],
        )

    def test_start_skips_when_file_lock_held_by_another_process(self):
        with patch("myweb.tasks.acquire_scheduler_lock", return_value=False):
            result = tasks.start()
        self.assertIsNone(result)
