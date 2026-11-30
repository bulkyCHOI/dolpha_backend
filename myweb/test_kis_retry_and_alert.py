from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests
from django.test import SimpleTestCase

from dolpha import trading_engine
from dolpha.kis import trade as kis_trade
from dolpha.kis.credentials import KisCredential


def _dummy_cred():
    return SimpleNamespace(
        app_key="test-key",
        app_secret="test-secret",
        account_no="12345678",
        account_cd="01",
        is_virtual=True,
        url_base="https://openapivts.koreainvestment.com:29443",
        token_cache_key="VIRTUAL:test-key",
    )


class KisGetRetryTests(SimpleTestCase):
    def test_get_balance_retries_once_on_timeout_and_uses_rate_limit(self):
        cred = _dummy_cred()
        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {
            "rt_cd": "0",
            "output2": [
                {
                    "scts_evlu_amt": "1000000",
                    "evlu_pfls_smtl_amt": "50000",
                    "tot_evlu_amt": "2000000",
                    "dnca_tot_amt": "1000000",
                    "pchs_amt_smtl_amt": "950000",
                    "bfdy_tot_asst_evlu_amt": "2000000",
                }
            ],
        }

        rate_limit_calls = []

        class _FakeRateLimit:
            def __init__(self, account=None):
                rate_limit_calls.append(account)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with (
            patch.object(kis_trade, "resolve_credential", return_value=cred),
            patch.object(kis_trade, "GetHeaders", return_value={"authorization": "Bearer x"}),
            patch.object(kis_trade, "rate_limit", side_effect=_FakeRateLimit),
            patch.object(kis_trade.time, "sleep"),
            patch.object(
                kis_trade.requests,
                "get",
                side_effect=[requests.exceptions.ReadTimeout("read timed out"), ok_resp],
            ) as mock_get,
        ):
            result = kis_trade.GetBalance(cred)

        self.assertEqual(result["TotalMoney"], 2000000.0)
        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(len(rate_limit_calls), 2)

    def test_order_post_does_not_retry_on_timeout(self):
        cred = _dummy_cred()
        with (
            patch.object(kis_trade, "resolve_credential", return_value=cred),
            patch.object(kis_trade, "GetHeaders", return_value={"authorization": "Bearer x"}),
            patch.object(kis_trade, "GetHashKey", return_value="hash"),
            patch.object(kis_trade, "_sleep"),
            patch.object(
                kis_trade.requests,
                "post",
                side_effect=requests.exceptions.ReadTimeout("order timeout"),
            ) as mock_post,
        ):
            with self.assertRaises(requests.exceptions.ReadTimeout):
                kis_trade.MakeBuyMarketOrder("005930", 1, account=cred)

        self.assertEqual(mock_post.call_count, 1)


class SnapshotAlertThresholdTests(SimpleTestCase):
    def setUp(self):
        with trading_engine._SNAPSHOT_ALERT_LOCK:
            trading_engine._SNAPSHOT_ALERT_COUNTS.clear()

    def tearDown(self):
        with trading_engine._SNAPSHOT_ALERT_LOCK:
            trading_engine._SNAPSHOT_ALERT_COUNTS.clear()

    def test_alert_sent_only_on_third_consecutive_failure_and_resets_on_recovery(self):
        with patch.object(trading_engine.telegram_notifier, "notify_alert_async") as mock_notify:
            # 1회, 2회 실패 -> 미발송
            trading_engine._record_snapshot_failure("VIRTUAL:acc1", "보유종목 조회 실패", "fail 1")
            trading_engine._record_snapshot_failure("VIRTUAL:acc1", "보유종목 조회 실패", "fail 2")
            self.assertEqual(mock_notify.call_count, 0)

            # 3회째 실패 -> 1회 발송
            trading_engine._record_snapshot_failure("VIRTUAL:acc1", "보유종목 조회 실패", "fail 3")
            self.assertEqual(mock_notify.call_count, 1)
            self.assertEqual(mock_notify.call_args[0][0], "보유종목 조회 실패")

            # 4회째 연속 실패 -> 중복 발송 안 함
            trading_engine._record_snapshot_failure("VIRTUAL:acc1", "보유종목 조회 실패", "fail 4")
            self.assertEqual(mock_notify.call_count, 1)

            # 회복 -> 회복 알림 1회 및 상태 초기화
            trading_engine._record_snapshot_recovery("VIRTUAL:acc1", "보유종목 조회 실패", "모의계좌")
            self.assertEqual(mock_notify.call_count, 2)
            self.assertEqual(mock_notify.call_args[0][0], "보유종목 조회 실패 회복")

            # 초기화 이후 다시 1회 실패 -> 미발송
            trading_engine._record_snapshot_failure("VIRTUAL:acc1", "보유종목 조회 실패", "fail again")
            self.assertEqual(mock_notify.call_count, 2)
