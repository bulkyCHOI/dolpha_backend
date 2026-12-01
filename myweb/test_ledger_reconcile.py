from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from django.test import SimpleTestCase

from myweb.models import TradeEntry


class LedgerReconcileTests(SimpleTestCase):
    def test_entry_types_contains_ledger_adjustment(self):
        codes = dict(TradeEntry.ENTRY_TYPES)
        self.assertIn("LEDGER_ADJUSTMENT", codes)
        self.assertEqual(codes["LEDGER_ADJUSTMENT"], "장부정리")

    @patch("myweb.models.TradeEntry.objects")
    def test_compute_daily_stats_excludes_ledger_adjustment(self, mock_objects):
        from dolpha.theme_surge.entry_context import load_daily_stats

        qs = MagicMock()
        mock_objects.filter.return_value = qs
        qs.exclude.return_value = qs
        qs.filter.return_value = qs
        qs.count.return_value = 0
        qs.order_by.return_value.values.return_value = []

        now = datetime(2026, 11, 24, 10, 0, tzinfo=ZoneInfo("Asia/Seoul"))
        load_daily_stats(MagicMock(), now)

        qs.exclude.assert_called_once_with(entry_type="LEDGER_ADJUSTMENT")

    @patch("dolpha.trading_engine.telegram_notifier.notify_alert_async")
    @patch("dolpha.trading_engine.TradingConfig.objects")
    def test_reconcile_positions_returns_diff_report_and_alerts(self, mock_cfg_qs, mock_alert):
        from dolpha.trading_engine import TradingEngine

        engine = TradingEngine.__new__(TradingEngine)
        engine.user = MagicMock()

        cfg = SimpleNamespace(
            id=10,
            stock_code="000400",
            stock_name="롯데렌탈",
            strategy_type="theme_surge",
        )
        mock_cfg_qs.filter.return_value = [cfg]

        buy_qs = MagicMock()
        buy_qs.exists.return_value = True
        engine._buy_entries = MagicMock(return_value=buy_qs)
        engine._credential_for = MagicMock(
            return_value=SimpleNamespace(token_cache_key="acct_1")
        )
        from dolpha.trading_engine import NetPosition
        engine._config_net_position = MagicMock(return_value=NetPosition(qty=10, avg_price=0.0))
        engine._reconcile_partial_fills = MagicMock()
        engine._deactivate_config = MagicMock()
        engine._warn_orphan_positions = MagicMock()

        diffs = engine._reconcile_positions({"acct_1": [{"StockCode": "005930"}]})

        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0]["stock_code"], "000400")
        self.assertEqual(diffs[0]["ledger_qty"], 10)
        self.assertEqual(diffs[0]["account_qty"], 0)
        self.assertEqual(diffs[0]["action"], "deactivated")
        mock_alert.assert_called_once()

    @patch("dolpha.trading_engine.telegram_notifier.notify_alert_async")
    @patch("dolpha.trading_engine.KIS.GetMyStockList", side_effect=RuntimeError("보유종목 조회 실패(EGW00215)"))
    @patch("dolpha.trading_engine.KIS.GetBalance", return_value={"TotalMoney": 1000000, "RemainMoney": 1000000})
    @patch("dolpha.trading_engine.credential_for_account", return_value=SimpleNamespace(token_cache_key="acct_1"))
    @patch("dolpha.trading_engine.get_active_accounts")
    def test_load_account_snapshots_alerts_on_egw00215(
        self, mock_active_accts, _mock_cred, _mock_bal, _mock_stocks, mock_alert
    ):
        from dolpha.trading_engine import TradingEngine, _SNAPSHOT_ALERT_COUNTS

        _SNAPSHOT_ALERT_COUNTS.clear()
        engine = TradingEngine.__new__(TradingEngine)
        engine.user = MagicMock()
        mock_active_accts.return_value = [SimpleNamespace(name="가상계좌1")]

        # 1~2회 연속 실패 시에는 알림을 보내지 않음
        for _ in range(2):
            balances, holdings = engine._load_account_snapshots()
            self.assertIn("acct_1", balances)
            self.assertEqual(holdings, {})
        mock_alert.assert_not_called()

        # 3회 연속 실패 시 1회 알림 발송
        balances, holdings = engine._load_account_snapshots()
        self.assertIn("acct_1", balances)
        self.assertEqual(holdings, {})
        mock_alert.assert_called_once()
        self.assertEqual(mock_alert.call_args[0][0], "보유종목 조회 실패")
        self.assertIn("EGW00215", mock_alert.call_args[0][1])

    @patch("myweb.models.TradeEntry.objects")
    @patch("dolpha.kis.trade.GetMyStockList")
    @patch("dolpha.kis.credentials.credential_for_account", return_value=MagicMock())
    def test_build_snapshot_ledger_diff_report(self, _mock_cred, mock_stocks, mock_entry_qs):
        from myweb.tasks import build_snapshot_ledger_diff_report

        mock_stocks.return_value = [
            {"StockCode": "005930", "StockName": "삼성전자", "StockAmt": "5"},
        ]
        qs = MagicMock()
        mock_entry_qs.filter.return_value = qs
        qs.exclude.return_value = qs
        qs.values.return_value = [
            {"stock_code": "005930", "stock_name": "삼성전자", "trade_type": "BUY", "filled_quantity": 5},
            {"stock_code": "000400", "stock_name": "롯데렌탈", "trade_type": "BUY", "filled_quantity": 10},
        ]

        user = SimpleNamespace(id=1)
        account = SimpleNamespace(name="가상계좌1")
        report = build_snapshot_ledger_diff_report(user, date(2026, 11, 24), account)

        self.assertEqual(len(report["diffs"]), 1)
        self.assertEqual(report["diffs"][0]["stock_code"], "000400")
        self.assertEqual(report["diffs"][0]["account_qty"], 0)
        self.assertEqual(report["diffs"][0]["ledger_qty"], 10)
        self.assertEqual(report["diffs"][0]["diff"], -10)
