from datetime import datetime
from unittest.mock import MagicMock, patch

from django.test import TestCase
from pytz import timezone as pytz_tz

from dolpha.data_quality import detect_minute_bar_gaps
from dolpha.kis.minute import GetMinuteOhlcvRecentKR
from dolpha.theme_surge.patterns import fill_minute_bar_gaps
from dolpha.trading_engine import MAX_BACKFILLS_PER_CYCLE, TradingEngine
from myweb.models import StockMinuteOhlcv


class GetMinuteOhlcvRecentKRTests(TestCase):
    @patch("dolpha.kis.minute.kis_get_with_retry")
    @patch("dolpha.kis.minute.GetHeaders", return_value={"authorization": "Bearer x"})
    @patch("dolpha.kis.minute.get_url_base", return_value="https://example.com")
    def test_calls_kis_api_exactly_once(self, _mock_url, _mock_headers, mock_get):
        mock_res = MagicMock()
        mock_res.status_code = 200
        mock_res.json.return_value = {
            "rt_cd": "0",
            "output2": [
                {
                    "stck_bsop_date": "20261207",
                    "stck_cntg_hour": "090400",
                    "stck_oprc": "150000",
                    "stck_hgpr": "151000",
                    "stck_lwpr": "149500",
                    "stck_prpr": "150500",
                    "cntg_vol": "1200",
                },
                {
                    "stck_bsop_date": "20261207",
                    "stck_cntg_hour": "090100",
                    "stck_oprc": "149000",
                    "stck_hgpr": "149500",
                    "stck_lwpr": "148500",
                    "stck_prpr": "149200",
                    "cntg_vol": "800",
                },
            ],
        }
        mock_get.return_value = mock_res

        bars = GetMinuteOhlcvRecentKR("018260", end_hhmmss="090400")

        self.assertEqual(mock_get.call_count, 1)
        self.assertEqual([b["time"] for b in bars], ["09:01", "09:04"])


class CollectPrevMinuteBarTests(TestCase):
    @patch("dolpha.kis.minute.GetMinuteOhlcvRecentKR")
    @patch("dolpha.trading_engine.datetime")
    def test_saves_missing_confirmed_bars_including_0901(self, mock_dt, mock_recent):
        kst = pytz_tz("Asia/Seoul")
        mock_dt.now.return_value = kst.localize(datetime(2026, 12, 7, 9, 5, 7))
        mock_dt.strptime = datetime.strptime

        # 이미 DB에 09:00, 09:02, 09:03은 있고 09:01만 누락된 상태 (삼성SDS 12/7 케이스)
        for minute_val in (0, 2, 3):
            StockMinuteOhlcv.objects.create(
                stock_code="018260",
                bar_datetime=datetime(2026, 12, 7, 9, minute_val),
                open=150000,
                high=150500,
                low=149500,
                close=150200,
                volume=1000,
            )

        mock_recent.return_value = [
            {"datetime": "2026-12-07 09:00:00", "time": "09:00", "open": 150000, "high": 150500, "low": 149500, "close": 150200, "volume": 1000},
            {"datetime": "2026-12-07 09:01:00", "time": "09:01", "open": 150200, "high": 150800, "low": 150100, "close": 150700, "volume": 500},
            {"datetime": "2026-12-07 09:02:00", "time": "09:02", "open": 150700, "high": 151000, "low": 150500, "close": 150900, "volume": 700},
            {"datetime": "2026-12-07 09:03:00", "time": "09:03", "open": 150900, "high": 151200, "low": 150600, "close": 151100, "volume": 600},
            {"datetime": "2026-12-07 09:04:00", "time": "09:04", "open": 151100, "high": 151500, "low": 151000, "close": 151400, "volume": 900},
        ]

        engine = TradingEngine.__new__(TradingEngine)
        engine._collect_prev_minute_bar("018260")

        self.assertEqual(mock_recent.call_count, 1)
        saved_times = sorted(
            dt.astimezone(kst).strftime("%H:%M")
            for dt in StockMinuteOhlcv.objects.filter(stock_code="018260").values_list("bar_datetime", flat=True)
        )
        self.assertEqual(saved_times, ["09:00", "09:01", "09:02", "09:03", "09:04"])


class BackfillGapDetectionTests(TestCase):
    def setUp(self):
        TradingEngine._backfill_done_date = ""
        TradingEngine._backfilled_at = {}
        TradingEngine._post_close_backfill_date = ""

    def test_detect_minute_bar_gaps_finds_middle_gap(self):
        # 09:00, 09:02만 있고 09:01이 빠진 상태 (09:03 기준 기대 3봉, 실제 2봉)
        StockMinuteOhlcv.objects.create(
            stock_code="018260",
            bar_datetime=datetime(2026, 12, 7, 9, 0),
            open=100, high=100, low=100, close=100, volume=10,
        )
        StockMinuteOhlcv.objects.create(
            stock_code="018260",
            bar_datetime=datetime(2026, 12, 7, 9, 2),
            open=100, high=100, low=100, close=100, volume=10,
        )
        gap = detect_minute_bar_gaps("018260", now=datetime(2026, 12, 7, 9, 3, 7))
        self.assertEqual(gap["expected"], 3)
        self.assertEqual(gap["actual"], 2)
        self.assertEqual(gap["missing"], 1)
        self.assertTrue(gap["has_gap"])

    @patch.object(TradingEngine, "_backfill_today_bars", return_value=True)
    @patch("dolpha.trading_engine.datetime")
    def test_post_close_backfill_runs_once_and_respects_cap(self, mock_dt, mock_backfill):
        mock_dt.now.return_value = datetime(2026, 12, 7, 15, 31, 7)

        engine = TradingEngine.__new__(TradingEngine)
        engine.trading_configs = [
            MagicMock(stock_code="018260"),
            MagicMock(stock_code="005930"),
            MagicMock(stock_code="000660"),
        ]
        # 이미 장중에 백필된 상태였더라도 15:31 이후 1회 정리 백필이 동작해야 함
        TradingEngine._backfill_done_date = "2026-12-07"
        TradingEngine._backfilled_at = {
            "018260": datetime(2026, 12, 7, 15, 30, 0),
            "005930": datetime(2026, 12, 7, 15, 30, 0),
            "000660": datetime(2026, 12, 7, 15, 30, 0),
        }

        engine._run_backfills()
        self.assertEqual(mock_backfill.call_count, MAX_BACKFILLS_PER_CYCLE)
        self.assertEqual(TradingEngine._post_close_backfill_date, "2026-12-07")


class FillMinuteBarGapsTests(TestCase):
    def test_fills_missing_minutes_with_prev_close_and_zero_volume(self):
        bars = [
            {"datetime": "2026-12-07 09:00:00", "time": "09:00", "open": 100, "high": 105, "low": 99, "close": 104, "volume": 500},
            {"datetime": "2026-12-07 09:03:00", "time": "09:03", "open": 104, "high": 106, "low": 103, "close": 105, "volume": 300},
        ]
        filled = fill_minute_bar_gaps(bars)
        self.assertEqual([b["time"] for b in filled], ["09:00", "09:01", "09:02", "09:03"])
        self.assertEqual(filled[1]["close"], 104)
        self.assertEqual(filled[1]["volume"], 0)
        self.assertEqual(filled[2]["open"], 104)
        self.assertEqual(filled[2]["volume"], 0)
        # 마지막 봉 이후는 채우지 않음
        self.assertEqual(filled[-1]["time"], "09:03")


class FillMinuteBarGapsEpochTimeTests(TestCase):
    """entry_chart 분봉은 time 이 epoch 초(int)다 — len(int) TypeError 회귀 방지."""

    def test_epoch_int_time_fills_gaps_with_int_time(self):
        base = 1_796_000_400  # 분 경계 epoch
        bars = [
            {"time": base, "open": 100, "high": 101, "low": 99, "close": 100, "volume": 10},
            {"time": base + 180, "open": 102, "high": 103, "low": 101, "close": 102, "volume": 20},
        ]

        filled = fill_minute_bar_gaps(bars)

        self.assertEqual([b["time"] for b in filled], [base, base + 60, base + 120, base + 180])
        self.assertEqual(filled[1]["close"], 100)
        self.assertEqual(filled[1]["volume"], 0)
