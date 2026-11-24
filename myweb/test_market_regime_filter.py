from datetime import date, timedelta
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings

from dolpha.theme_surge.entry import EntryDecision
from dolpha.theme_surge.market_regime import is_market_bearish
from dolpha.trading_engine import TradingEngine
from myweb.models import IndexOHLCV, StockIndex, TradingConfig


class MarketRegimeFilterTest(TestCase):
    def setUp(self):
        self.kospi = StockIndex.objects.create(code="0001", name="종합(KOSPI)", market="KOSPI")
        self.kosdaq = StockIndex.objects.create(code="1001", name="종합(KOSDAQ)", market="KOSDAQ")
        self.ref_date = date(2026, 11, 24)

    def _seed_index(self, stock_index: StockIndex, closes: list[float]):
        # closes[0] is oldest, closes[-1] is yesterday (ref_date - 1)
        n = len(closes)
        for i, close in enumerate(closes):
            d = self.ref_date - timedelta(days=n - i)
            IndexOHLCV.objects.create(code=stock_index, date=d, close=close)

    def test_both_below_ma20_is_bearish(self):
        # 19일 동안 100, 전일 80 -> MA20 = 99.0, 전일 종가 80 < 99.0
        self._seed_index(self.kospi, [100.0] * 19 + [80.0])
        self._seed_index(self.kosdaq, [200.0] * 19 + [160.0])
        bearish, detail = is_market_bearish(reference_date=self.ref_date)
        self.assertTrue(bearish)
        self.assertTrue(detail["kospi_below"])
        self.assertTrue(detail["kosdaq_below"])

    def test_only_one_below_ma20_is_not_bearish(self):
        self._seed_index(self.kospi, [100.0] * 19 + [80.0])
        self._seed_index(self.kosdaq, [200.0] * 19 + [220.0])
        bearish, detail = is_market_bearish(reference_date=self.ref_date)
        self.assertFalse(bearish)
        self.assertTrue(detail["kospi_below"])
        self.assertFalse(detail["kosdaq_below"])

    def test_insufficient_data_is_not_bearish(self):
        self._seed_index(self.kospi, [100.0] * 10 + [80.0])
        self._seed_index(self.kosdaq, [200.0] * 19 + [160.0])
        bearish, _ = is_market_bearish(reference_date=self.ref_date)
        self.assertFalse(bearish)

    @override_settings(THEME_SURGE_MARKET_REGIME_FILTER=True)
    def test_check_theme_surge_entry_blocks_when_bearish(self):
        User = get_user_model()
        user = User.objects.create_user(username="regime_u1", password="pw")
        config = TradingConfig.objects.create(
            user=user,
            stock_code="005930",
            stock_name="삼성전자",
            strategy_type="theme_surge",
            is_active=True,
        )
        engine = TradingEngine(user)
        passed_decision = EntryDecision(
            passed=True,
            reason="조건 충족",
            has_pullback=True,
            has_breakout=True,
            has_foreign_buying=True,
            prev_high=70000.0,
        )
        with (
            patch("dolpha.theme_surge.check_theme_surge_entry", return_value=passed_decision),
            patch.object(engine, "_already_entered_on", return_value=False),
            patch.object(engine, "_theme_entry_context", return_value={"block_reason": ""}),
            patch.object(engine, "_save_theme_entry_signal"),
            patch.object(engine, "_apply_theme_exit_levels"),
            patch(
                "dolpha.theme_surge.market_regime.is_market_bearish",
                return_value=(
                    True,
                    {"kospi_close": 2400.0, "kospi_ma": 2500.0, "kosdaq_close": 700.0, "kosdaq_ma": 750.0},
                ),
            ),
        ):
            self.assertFalse(engine.check_theme_surge_entry(config, 71000.0))

    @override_settings(THEME_SURGE_MARKET_REGIME_FILTER=False)
    def test_check_theme_surge_entry_allows_when_filter_disabled(self):
        User = get_user_model()
        user = User.objects.create_user(username="regime_u2", password="pw")
        config = TradingConfig.objects.create(
            user=user,
            stock_code="005930",
            stock_name="삼성전자",
            strategy_type="theme_surge",
            is_active=True,
        )
        engine = TradingEngine(user)
        passed_decision = EntryDecision(
            passed=True,
            reason="조건 충족",
            has_pullback=True,
            has_breakout=True,
            has_foreign_buying=True,
            prev_high=70000.0,
        )
        with (
            patch("dolpha.theme_surge.check_theme_surge_entry", return_value=passed_decision),
            patch.object(engine, "_already_entered_on", return_value=False),
            patch.object(engine, "_theme_entry_context", return_value={"block_reason": ""}),
            patch.object(engine, "_save_theme_entry_signal"),
            patch.object(engine, "_apply_theme_exit_levels"),
            patch("dolpha.theme_surge.market_regime.is_market_bearish", return_value=(True, {})),
        ):
            self.assertTrue(engine.check_theme_surge_entry(config, 71000.0))
