"""매매 안전장치 단위 테스트.

1. 전역 킬스위치 (settings.TRADING_KILL_SWITCH / TradingDefaults.global_kill_switch)
2. 실계좌 주문 시 별도 확인 플래그(real_order_confirmed / ALLOW_REAL_ORDERS) 없으면 거부
3. 일일 손실한도 도달 시 전체 매매 중지 옵션 (halt_all_trading_on_daily_loss)
4. 1회 주문금액 상한 (실계좌 기본 5%, 모의계좌 기본 미적용)
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings

from dolpha.kis.auth import KisCredential
from dolpha.kis.trade import (
    LAST_ORDER_ERROR,
    MakeBuyMarketOrder,
    MakeBuyMarketOrderUS,
    MakeSellMarketOrder,
)
from dolpha.theme_surge.entry_gates import DailyStats
from dolpha.trading_engine import TradingEngine
from myweb.models import KisAccount, TradingConfig, TradingDefaults

User = get_user_model()


def _make_cred(is_virtual: bool, real_order_confirmed: bool = False) -> KisCredential:
    return KisCredential(
        app_key="app_key",
        app_secret="app_secret",
        account_no="12345678",
        account_cd="01",
        is_virtual=is_virtual,
        label="TEST",
        real_order_confirmed=real_order_confirmed,
    )


class KisTradeSafetyTests(TestCase):
    @override_settings(TRADING_KILL_SWITCH=True)
    @patch("dolpha.kis.trade.requests.post")
    @patch("dolpha.kis.trade.resolve_credential")
    def test_global_kill_switch_blocks_buy_orders(self, mock_resolve, mock_post):
        mock_resolve.return_value = _make_cred(is_virtual=True)

        res_kr = MakeBuyMarketOrder("005930", 1)
        res_us = MakeBuyMarketOrderUS("NVDA", 1)

        self.assertIsNone(res_kr)
        self.assertIsNone(res_us)
        self.assertIn("킬스위치", LAST_ORDER_ERROR.get("buy", ""))
        mock_post.assert_not_called()

    @override_settings(TRADING_KILL_SWITCH=False, ALLOW_REAL_ORDERS=False)
    @patch("dolpha.kis.trade.requests.post")
    @patch("dolpha.kis.trade.resolve_credential")
    def test_real_account_rejected_without_confirmation(self, mock_resolve, mock_post):
        mock_resolve.return_value = _make_cred(is_virtual=False, real_order_confirmed=False)

        buy_res = MakeBuyMarketOrder("005930", 1)
        sell_res = MakeSellMarketOrder("005930", 1)

        self.assertIsNone(buy_res)
        self.assertIsNone(sell_res)
        self.assertIn("실계좌 주문 확인 플래그", LAST_ORDER_ERROR.get("buy", ""))
        self.assertIn("실계좌 주문 확인 플래그", LAST_ORDER_ERROR.get("sell", ""))
        mock_post.assert_not_called()

    @override_settings(TRADING_KILL_SWITCH=False, ALLOW_REAL_ORDERS=False)
    @patch("dolpha.kis.trade.GetHashKey", return_value="hash")
    @patch("dolpha.kis.trade.GetHeaders", return_value={})
    @patch("dolpha.kis.trade.requests.post")
    @patch("dolpha.kis.trade.resolve_credential")
    def test_real_account_allowed_when_confirmed(
        self, mock_resolve, mock_post, _mock_headers, _mock_hash
    ):
        mock_resolve.return_value = _make_cred(is_virtual=False, real_order_confirmed=True)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "rt_cd": "0",
            "output": {"KRX_FWDG_ORD_ORGNO": "1", "ODNO": "2", "ORD_TMD": "090000"},
        }
        mock_post.return_value = mock_resp

        res = MakeBuyMarketOrder("005930", 1)
        self.assertIsNotNone(res)
        mock_post.assert_called_once()

    @override_settings(TRADING_KILL_SWITCH=False, ALLOW_REAL_ORDERS=False)
    @patch("dolpha.kis.trade.GetHashKey", return_value="hash")
    @patch("dolpha.kis.trade.GetHeaders", return_value={})
    @patch("dolpha.kis.trade.requests.post")
    @patch("dolpha.kis.trade.resolve_credential")
    def test_virtual_account_unaffected_by_defaults(
        self, mock_resolve, mock_post, _mock_headers, _mock_hash
    ):
        mock_resolve.return_value = _make_cred(is_virtual=True, real_order_confirmed=False)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "rt_cd": "0",
            "output": {"KRX_FWDG_ORD_ORGNO": "1", "ODNO": "2", "ORD_TMD": "090000"},
        }
        mock_post.return_value = mock_resp

        res = MakeBuyMarketOrder("005930", 1)
        self.assertIsNotNone(res)
        mock_post.assert_called_once()


class TradingEngineSafetyTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="safety_tester", password="pw")
        self.defaults = TradingDefaults.objects.create(user=self.user)
        self.virtual_account = KisAccount.objects.create(
            user=self.user,
            name="모의계좌",
            account_type="VIRTUAL",
            account_no="50000001",
            account_cd="01",
            encrypted_app_key="enc_k",
            encrypted_app_secret="enc_s",
            is_default=True,
            is_active=True,
        )
        self.config = TradingConfig.objects.create(
            user=self.user,
            stock_code="005930",
            stock_name="삼성전자",
            strategy_type="theme_surge",
            is_active=True,
        )

    def test_db_kill_switch_blocks_execute_buy_order(self):
        self.defaults.global_kill_switch = True
        self.defaults.save()

        engine = TradingEngine(user=self.user)
        with patch("dolpha.trading_engine.KIS.MakeBuyMarketOrder") as mock_buy:
            ok = engine.execute_buy_order(self.config, 1_000_000, 50_000)

        self.assertFalse(ok)
        mock_buy.assert_not_called()

    def test_daily_loss_halt_option_stops_all_trading(self):
        self.defaults.halt_all_trading_on_daily_loss = True
        self.defaults.theme_surge_daily_max_losses = 1
        self.defaults.save()

        engine = TradingEngine(user=self.user)
        with patch(
            "dolpha.theme_surge.entry_context.load_daily_stats",
            return_value=DailyStats(rounds_started=1, realized_losses=1, realized_pnl=-500_000),
        ):
            self.assertTrue(engine._is_daily_loss_halt_active())
            with patch("dolpha.trading_engine.KIS.MakeSellMarketOrder") as mock_sell:
                ok = engine.execute_sell_order(
                    self.config,
                    reason="손절",
                    current_price=50_000,
                    holding_info={"qty": 10, "avg_price": 55_000},
                )
            self.assertFalse(ok)
            mock_sell.assert_not_called()

    def test_daily_loss_halt_disabled_by_default(self):
        engine = TradingEngine(user=self.user)
        with patch(
            "dolpha.theme_surge.entry_context.load_daily_stats",
            return_value=DailyStats(rounds_started=1, realized_losses=1, realized_pnl=-500_000),
        ):
            self.assertFalse(engine._is_daily_loss_halt_active())

    def test_order_amount_cap_virtual_vs_real(self):
        engine = TradingEngine(user=self.user)
        capital = 100_000_000.0

        # 모의계좌 기본값: 기존 20% 상한 유지
        with patch.object(engine, "_credential_for", return_value=_make_cred(is_virtual=True)):
            capped_virtual = engine._cap_position_amount(self.config, 30_000_000.0, capital)
        self.assertEqual(capped_virtual, 20_000_000.0)

        # 실계좌 기본값: 5% 상한 적용
        with patch.object(
            engine, "_credential_for", return_value=_make_cred(is_virtual=False, real_order_confirmed=True)
        ):
            capped_real = engine._cap_position_amount(self.config, 30_000_000.0, capital)
        self.assertEqual(capped_real, 5_000_000.0)

        # 사용자 지정 상한(3%) 적용
        self.defaults.max_order_amount_pct = 3.0
        self.defaults.save()
        with patch.object(engine, "_credential_for", return_value=_make_cred(is_virtual=True)):
            capped_custom = engine._cap_position_amount(self.config, 30_000_000.0, capital)
        self.assertEqual(capped_custom, 3_000_000.0)
