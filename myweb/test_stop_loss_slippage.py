from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.test import TestCase

from dolpha.trading_engine import TradingEngine
from myweb.models import TradeEntry, TradingConfig

User = get_user_model()


class StopLossSlippageTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="stoploss_user", password="pw")
        self.config = TradingConfig.objects.create(
            user=self.user,
            stock_code="041510",
            stock_name="에스엠",
            trading_mode="manual",
            strategy_type="theme_surge",
            stop_loss=3.9,
            theme_pullback_low=93600.0,
            is_active=True,
        )
        TradeEntry.objects.create(
            user=self.user,
            trading_config=self.config,
            stock_code="041510",
            stock_name="에스엠",
            trade_type="BUY",
            entry_type="ENTRY_1",
            order_no="10001",
            order_quantity=10,
            order_price=97400,
            filled_quantity=10,
            filled_price=97400,
            filled_amount=974000,
            status="FILLED",
        )
        self.engine = TradingEngine(self.user)
        self.engine._credential_for = lambda cfg: MagicMock(token_cache_key="test")
        self.engine._reconcile_partial_fills = lambda cfg: None
        self.engine._deactivate_config = lambda cfg: True

    @patch("dolpha.trading_engine.telegram_notifier")
    @patch("dolpha.trading_engine.KIS")
    def test_default_stop_loss_uses_market_order(self, mock_kis, _mock_tg):
        mock_kis.MakeSellMarketOrder.return_value = {"OrderNum": "1", "OrderNum2": "20001", "OrderTime": "093000"}
        mock_kis.GetOrderFill.return_value = {
            "filled_qty": 10, "remain_qty": 0, "avg_price": 93500.0, "filled_amount": 935000.0, "cancelled": False
        }
        mock_kis.GetMyStockList.return_value = []

        ok = self.engine.execute_sell_order(
            self.config, reason="손절", current_price=93500.0, holding_info={"qty": 10, "avg_price": 97400.0}
        )
        self.assertTrue(ok)
        mock_kis.MakeSellMarketOrder.assert_called_once()
        mock_kis.MakeSellIOCOrder.assert_not_called()

    @patch("dolpha.trading_engine.telegram_notifier")
    @patch("dolpha.trading_engine.KIS")
    def test_ioc_option_uses_ioc_order_for_stop_loss_only(self, mock_kis, _mock_tg):
        self.config.stop_loss_order_type = "ioc"
        mock_kis.MakeSellIOCOrder.return_value = {"OrderNum": "1", "OrderNum2": "20002", "OrderTime": "093000"}
        mock_kis.MakeSellMarketOrder.return_value = {"OrderNum": "1", "OrderNum2": "20003", "OrderTime": "093100"}
        mock_kis.GetOrderFill.return_value = {
            "filled_qty": 10, "remain_qty": 0, "avg_price": 93500.0, "filled_amount": 935000.0, "cancelled": False
        }
        mock_kis.GetMyStockList.return_value = []

        ok = self.engine.execute_sell_order(
            self.config, reason="손절", current_price=93500.0, holding_info={"qty": 10, "avg_price": 97400.0}
        )
        self.assertTrue(ok)
        mock_kis.MakeSellIOCOrder.assert_called_once()
        mock_kis.MakeSellMarketOrder.assert_not_called()

        mock_kis.reset_mock()
        mock_kis.MakeSellMarketOrder.return_value = {"OrderNum": "1", "OrderNum2": "20004", "OrderTime": "093200"}
        ok_tp = self.engine.execute_sell_order(
            self.config, reason="익절", current_price=105000.0, holding_info={"qty": 10, "avg_price": 97400.0}
        )
        self.assertTrue(ok_tp)
        mock_kis.MakeSellMarketOrder.assert_called_once()
        mock_kis.MakeSellIOCOrder.assert_not_called()

    @patch("dolpha.trading_engine.order_log")
    @patch("dolpha.trading_engine.telegram_notifier")
    @patch("dolpha.trading_engine.KIS")
    def test_gap_stop_loss_logs_gap_warning(self, mock_kis, _mock_tg, mock_order_log):
        mock_kis.MakeSellMarketOrder.return_value = {"OrderNum": "1", "OrderNum2": "20005", "OrderTime": "093000"}
        mock_kis.GetOrderFill.return_value = {
            "filled_qty": 10, "remain_qty": 0, "avg_price": 90000.0, "filled_amount": 900000.0, "cancelled": False
        }
        mock_kis.GetMyStockList.return_value = []

        ok = self.engine.execute_sell_order(
            self.config, reason="손절", current_price=90000.0, holding_info={"qty": 10, "avg_price": 97400.0}
        )
        self.assertTrue(ok)
        gap_logs = [c.args[0] for c in mock_order_log.call_args_list if "[갭손절]" in c.args[0]]
        self.assertEqual(len(gap_logs), 1)
        self.assertIn("93,600원 → 현재가=90,000원", gap_logs[0])
