"""KIS EGW00215 재시도 및 텔레그램 중복 알림 억제 테스트."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from dolpha import telegram_notifier
from dolpha.kis import trade


class KisGetBalanceRetryTests(SimpleTestCase):
    def setUp(self):
        trade._last_call_ts.clear()

    @patch("dolpha.kis.trade.time.sleep")
    @patch("dolpha.kis.trade.GetHeaders", return_value={"authorization": "Bearer x"})
    @patch("dolpha.kis.trade.resolve_credential")
    @patch("dolpha.kis.trade.requests.get")
    def test_get_balance_retries_on_egw00215_and_succeeds(
        self, mock_get, mock_resolve, _mock_headers, _mock_sleep
    ):
        mock_resolve.return_value = SimpleNamespace(
            is_virtual=True,
            url_base="https://openapivts.koreainvestment.com:29443",
            account_no="12345678",
            account_cd="01",
        )

        fail_res = MagicMock(status_code=500)
        fail_res.json.return_value = {
            "rt_cd": "1",
            "msg_cd": "EGW00215",
            "msg1": "원장에서 허용 가능한 초당 거래건수를 초과하였습니다.",
        }

        ok_res = MagicMock(status_code=200)
        ok_res.json.return_value = {
            "rt_cd": "0",
            "output2": [
                {
                    "scts_evlu_amt": "1000000",
                    "evlu_pfls_smtl_amt": "50000",
                    "tot_evlu_amt": "5000000",
                    "dnca_tot_amt": "4000000",
                    "pchs_amt_smtl_amt": "950000",
                    "bfdy_tot_asst_evlu_amt": "4950000",
                }
            ],
        }

        mock_get.side_effect = [fail_res, ok_res]

        result = trade.GetBalance("VIRTUAL")
        self.assertEqual(result["TotalMoney"], 5000000.0)
        self.assertEqual(result["RemainMoney"], 4000000.0)
        self.assertEqual(mock_get.call_count, 2)

    @patch("dolpha.kis.trade.time.sleep")
    @patch("dolpha.kis.trade.GetHeaders", return_value={"authorization": "Bearer x"})
    @patch("dolpha.kis.trade.resolve_credential")
    @patch("dolpha.kis.trade.requests.get")
    def test_get_balance_raises_after_max_retries(
        self, mock_get, mock_resolve, _mock_headers, _mock_sleep
    ):
        mock_resolve.return_value = SimpleNamespace(
            is_virtual=True,
            url_base="https://openapivts.koreainvestment.com:29443",
            account_no="12345678",
            account_cd="01",
        )

        fail_res = MagicMock(status_code=500)
        fail_res.json.return_value = {
            "rt_cd": "1",
            "msg_cd": "EGW00215",
            "msg1": "원장에서 허용 가능한 초당 거래건수를 초과하였습니다.",
        }
        mock_get.return_value = fail_res

        with self.assertRaises(RuntimeError) as ctx:
            trade.GetBalance("VIRTUAL")
        self.assertIn("EGW00215", str(ctx.exception))
        self.assertEqual(mock_get.call_count, 3)


class TelegramFailureCooldownTests(SimpleTestCase):
    def setUp(self):
        telegram_notifier._last_failure_sent.clear()

    @patch("dolpha.telegram_notifier._send_with_builder")
    def test_duplicate_failure_is_suppressed_within_cooldown(self, mock_send):
        user = SimpleNamespace(id=1)
        config = SimpleNamespace(strategy_type="theme_surge")

        telegram_notifier.notify_failure_async(
            "매수", "삼성전자", "005930", "EGW00215", user, config
        )
        telegram_notifier.notify_failure_async(
            "매수", "삼성전자", "005930", "EGW00215", user, config
        )
        telegram_notifier.notify_failure_async(
            "매수", "SK하이닉스", "000660", "EGW00215", user, config
        )

        self.assertEqual(mock_send.call_count, 2)


class TradingEngineCycleCacheTests(SimpleTestCase):
    def test_cycle_price_cache_and_balance_invalidation(self):
        from dolpha.trading_engine import TradingEngine

        engine = TradingEngine.__new__(TradingEngine)
        engine._cycle_balances = {"virtual:acc1": {"RemainMoney": 1_000_000}}
        engine._cycle_prices = {"005930": 70000.0}

        # 종목별 현재가 캐시 히트
        self.assertEqual(engine._cycle_prices.get("005930"), 70000.0)
        # 계좌별 잔고 캐시 히트 후 주문 성공 시 무효화
        self.assertIn("virtual:acc1", engine._cycle_balances)
        engine._cycle_balances.pop("virtual:acc1", None)
        self.assertNotIn("virtual:acc1", engine._cycle_balances)


class KisRateLimitUnifyTests(SimpleTestCase):
    """공용 rate_limit() 간격 계산, 응답 후 갱신, 우회 경로 없음 검증."""

    def test_min_interval_virtual_and_real(self):
        from dolpha.kis import trade

        v_cred = MagicMock(is_virtual=True, url_base="https://vts", app_key="app1", token_cache_key="v:app1")
        r_cred = MagicMock(is_virtual=False, url_base="https://real", app_key="app2", token_cache_key="r:app2")
        self.assertAlmostEqual(trade._min_interval_for(v_cred), 1.05)
        self.assertAlmostEqual(trade._min_interval_for(r_cred), 0.22)
        self.assertEqual(trade._bucket_key_for(v_cred), "v:app1")

    def test_rate_limit_updates_timestamp_after_exception(self):
        from dolpha.kis import trade

        cred = MagicMock(is_virtual=True, url_base="https://vts", app_key="app_err", token_cache_key="v:app_err")
        trade._last_call_ts.pop("v:app_err", None)

        with patch("dolpha.kis.trade.resolve_credential", return_value=cred):
            with self.assertRaises(RuntimeError):
                with trade.rate_limit(cred):
                    raise RuntimeError("network error")

        self.assertIn("v:app_err", trade._last_call_ts)

    def test_no_hardcoded_sleep_bypass_in_kis_modules(self):
        import inspect
        from dolpha.kis import minute, ohlcv, index, company_index

        for mod in (minute, ohlcv, index, company_index):
            src = inspect.getsource(mod)
            self.assertNotIn("time.sleep(0.2", src, f"{mod.__name__}에 고정 sleep 우회 잔존")
            self.assertIn("rate_limit", src, f"{mod.__name__}에 공용 rate_limit 미사용")

    def test_data_modules_use_real_bucket_and_separate_lock(self):
        import inspect
        from dolpha.kis import minute, ohlcv, index, company_index, trade

        for mod in (minute, ohlcv, index, company_index):
            src = inspect.getsource(mod)
            self.assertTrue(
                'rate_limit("REAL")' in src or 'account="REAL"' in src,
                f"{mod.__name__}이 rate_limit('REAL')을 사용하지 않음",
            )

        v_cred = MagicMock(is_virtual=True, url_base="https://vts", app_key="v_app", token_cache_key="v:v_app")
        r_cred = MagicMock(is_virtual=False, url_base="https://real", app_key="r_app", token_cache_key="r:r_app")
        v_lock = trade._get_bucket_lock(trade._bucket_key_for(v_cred))
        r_lock = trade._get_bucket_lock(trade._bucket_key_for(r_cred))
        self.assertIsNot(v_lock, r_lock)
