import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from django.test import RequestFactory, SimpleTestCase

from dolpha.api_trading_status import get_trading_status


def _make_entry(
    stock_code,
    trade_type,
    filled_quantity,
    filled_price=10000,
    filled_at=None,
    entry_type="INITIAL",
    trading_config=None,
):
    now = filled_at or datetime(2026, 11, 20, 9, 30, tzinfo=ZoneInfo("Asia/Seoul"))
    return SimpleNamespace(
        stock_code=stock_code,
        trade_type=trade_type,
        status="FILLED",
        filled_quantity=filled_quantity,
        filled_price=filled_price,
        filled_at=now,
        created_at=now,
        entry_type=entry_type,
        trading_config=trading_config,
        trading_config_id=trading_config.id if trading_config else None,
    )


class GetTradingStatusTests(SimpleTestCase):
    def setUp(self):
        self.factory = RequestFactory()
        self.user = SimpleNamespace(id=1, username="tester")
        self.account = SimpleNamespace(id=1, name="메인계좌")

    def _mock_sell_qs(self, sold_by_code):
        def filter_side_effect(*args, **kwargs):
            code = kwargs.get("stock_code")
            sold = sold_by_code.get(code, 0)
            qs = MagicMock()
            qs.filter.return_value = qs
            qs.aggregate.return_value = {"total": sold}
            return qs

        return filter_side_effect

    @patch("dolpha.api_trading_status.Company.objects")
    @patch("dolpha.api_trading_status.TradingConfig.objects")
    @patch("dolpha.api_trading_status.TradingDefaults.objects")
    @patch("dolpha.api_trading_status.TradeEntry.objects")
    @patch("dolpha.strategy_account.get_active_accounts")
    @patch("dolpha.kis.credentials.credential_for_account")
    @patch("dolpha.kis.trade.GetMyStockList")
    @patch("dolpha.api_trading_status.get_authenticated_user")
    def test_kis_success_excludes_db_only_and_fully_sold_keeps_normal_holding(
        self,
        mock_auth,
        mock_get_stocks,
        mock_cred,
        mock_accounts,
        mock_te_objects,
        mock_defaults_objects,
        mock_cfg_objects,
        mock_company_objects,
    ):
        mock_auth.return_value = self.user
        mock_accounts.return_value = [self.account]
        mock_cred.return_value = MagicMock()
        mock_defaults_objects.get.return_value = None
        mock_cfg_objects.filter.return_value.order_by.return_value = []
        mock_company_objects.filter.return_value.first.return_value = None

        # KIS에는 삼성전기(009150) 10주만 보유, 롯데렌탈(089860)은 없음
        mock_get_stocks.return_value = [
            {
                "StockCode": "009150",
                "StockAmt": "10",
                "StockAvgPrice": "150000",
                "StockNowPrice": "155000",
                "StockRevenueMoney": "50000",
                "StockRevenueRate": "3.33",
                "StockName": "삼성전기",
            }
        ]

        # DB에는 롯데렌탈 매수 1481 + 삼성전기 매수 10
        lotte_buy = _make_entry("089860", "BUY", 1481, 30000)
        semco_buy = _make_entry("009150", "BUY", 10, 150000)

        buy_qs = MagicMock()
        buy_qs.order_by.return_value = [lotte_buy, semco_buy]

        def te_filter(*args, **kwargs):
            if kwargs.get("trade_type") == "BUY":
                return buy_qs
            return self._mock_sell_qs({"089860": 1481, "009150": 0})(*args, **kwargs)

        mock_te_objects.filter.side_effect = te_filter

        req = self.factory.get("/api/mypage/trading-status")
        resp = get_trading_status(req)
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.content)

        self.assertTrue(body["success"])
        self.assertFalse(body["has_db_fallback"])
        # 전량 매도된 롯데렌탈은 미표시
        self.assertNotIn("089860", body["data"])
        # 정상 보유 삼성전기는 유지
        self.assertIn("009150", body["data"])
        semco = body["data"]["009150"]
        self.assertEqual(semco["total_quantity"], 10)
        self.assertEqual(semco["avg_price"], 150000)
        self.assertEqual(semco["source"], "kis")
        self.assertFalse(semco["quantity_mismatch"])
        self.assertIsNone(semco["mismatch_warning"])

    @patch("dolpha.api_trading_status.logger")
    @patch("dolpha.api_trading_status.Company.objects")
    @patch("dolpha.api_trading_status.TradingConfig.objects")
    @patch("dolpha.api_trading_status.TradingDefaults.objects")
    @patch("dolpha.api_trading_status.TradeEntry.objects")
    @patch("dolpha.strategy_account.get_active_accounts")
    @patch("dolpha.kis.credentials.credential_for_account")
    @patch("dolpha.kis.trade.GetMyStockList")
    @patch("dolpha.api_trading_status.get_authenticated_user")
    def test_kis_failure_uses_db_net_qty_fallback_and_excludes_zero_net(
        self,
        mock_auth,
        mock_get_stocks,
        mock_cred,
        mock_accounts,
        mock_te_objects,
        mock_defaults_objects,
        mock_cfg_objects,
        mock_company_objects,
        mock_logger,
    ):
        mock_auth.return_value = self.user
        mock_accounts.return_value = [self.account]
        mock_cred.return_value = MagicMock()
        mock_get_stocks.side_effect = RuntimeError("KIS API timeout")
        mock_defaults_objects.get.return_value = None
        mock_cfg_objects.filter.return_value.order_by.return_value = []
        mock_company_objects.filter.return_value.first.return_value = None

        # 롯데렌탈: 매수 1481, 매도 1481 -> 순수량 0 (미표시)
        # 삼성전기: 매수 10, 매도 3 -> 순수량 7 (db_fallback으로 표시)
        lotte_buy = _make_entry("089860", "BUY", 1481, 30000)
        semco_buy = _make_entry("009150", "BUY", 10, 150000)

        buy_qs = MagicMock()
        buy_qs.order_by.return_value = [lotte_buy, semco_buy]

        def te_filter(*args, **kwargs):
            if kwargs.get("trade_type") == "BUY":
                return buy_qs
            return self._mock_sell_qs({"089860": 1481, "009150": 3})(*args, **kwargs)

        mock_te_objects.filter.side_effect = te_filter

        req = self.factory.get("/api/mypage/trading-status")
        resp = get_trading_status(req)
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.content)

        self.assertTrue(body["success"])
        self.assertTrue(body["has_db_fallback"])
        mock_logger.warning.assert_called_once()
        self.assertNotIn("089860", body["data"])
        self.assertIn("009150", body["data"])
        semco = body["data"]["009150"]
        self.assertEqual(semco["total_quantity"], 7)
        self.assertEqual(semco["avg_price"], 150000)
        self.assertEqual(semco["source"], "db_fallback")

    @patch("dolpha.api_trading_status.Company.objects")
    @patch("dolpha.api_trading_status.TradingConfig.objects")
    @patch("dolpha.api_trading_status.TradingDefaults.objects")
    @patch("dolpha.api_trading_status.TradeEntry.objects")
    @patch("dolpha.strategy_account.get_active_accounts")
    @patch("dolpha.kis.credentials.credential_for_account")
    @patch("dolpha.kis.trade.GetMyStockList")
    @patch("dolpha.api_trading_status.get_authenticated_user")
    def test_quantity_mismatch_sets_warning_field(
        self,
        mock_auth,
        mock_get_stocks,
        mock_cred,
        mock_accounts,
        mock_te_objects,
        mock_defaults_objects,
        mock_cfg_objects,
        mock_company_objects,
    ):
        mock_auth.return_value = self.user
        mock_accounts.return_value = [self.account]
        mock_cred.return_value = MagicMock()
        mock_defaults_objects.get.return_value = None
        mock_cfg_objects.filter.return_value.order_by.return_value = []
        mock_company_objects.filter.return_value.first.return_value = None

        # KIS는 8주, DB 순수량은 10주 -> 불일치 경고
        mock_get_stocks.return_value = [
            {
                "StockCode": "009150",
                "StockAmt": "8",
                "StockAvgPrice": "150000",
                "StockNowPrice": "155000",
                "StockRevenueMoney": "40000",
                "StockRevenueRate": "3.33",
                "StockName": "삼성전기",
            }
        ]
        semco_buy = _make_entry("009150", "BUY", 10, 150000)
        buy_qs = MagicMock()
        buy_qs.order_by.return_value = [semco_buy]

        def te_filter(*args, **kwargs):
            if kwargs.get("trade_type") == "BUY":
                return buy_qs
            return self._mock_sell_qs({"009150": 0})(*args, **kwargs)

        mock_te_objects.filter.side_effect = te_filter

        req = self.factory.get("/api/mypage/trading-status")
        resp = get_trading_status(req)
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.content)

        semco = body["data"]["009150"]
        self.assertEqual(semco["total_quantity"], 8)
        self.assertEqual(semco["source"], "kis")
        self.assertTrue(semco["quantity_mismatch"])
        self.assertIn("DB 순수량(10주)과 KIS 실제 잔고(8주)", semco["mismatch_warning"])
