from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from dolpha.trading_engine import MAX_BACKFILLS_PER_CYCLE
from myweb import tasks


class SchedulerTimingTests(SimpleTestCase):
    def test_auto_trading_cycle_and_theme_surge_scan_are_staggered(self):
        fake_scheduler = MagicMock()

        with patch("myweb.tasks.BackgroundScheduler", return_value=fake_scheduler), \
             patch("myweb.tasks.DjangoJobStore"), \
             patch("myweb.tasks._watchdog_started", True):
            tasks.start()

        jobs_by_id = {
            call.kwargs["id"]: call.kwargs
            for call in fake_scheduler.add_job.call_args_list
            if "id" in call.kwargs
        }

        auto_job = jobs_by_id["auto_trading_cycle"]
        theme_job = jobs_by_id["theme_surge_scan"]

        self.assertEqual(auto_job["second"], 7)
        self.assertEqual(auto_job["misfire_grace_time"], 30)
        self.assertEqual(theme_job["second"], 50)
        self.assertEqual(theme_job["misfire_grace_time"], 30)
        self.assertGreaterEqual(abs(theme_job["second"] - auto_job["second"]), 30)

    def test_max_backfills_per_cycle_is_capped(self):
        self.assertEqual(MAX_BACKFILLS_PER_CYCLE, 2)
