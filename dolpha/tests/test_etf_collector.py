"""ETF 분류·통계·dry-run 수집 단위 테스트 (DB·네트워크 없음)."""

from datetime import date
from unittest import mock

from django.test import SimpleTestCase

from dolpha.etf import collector
from dolpha.etf.classify import CATEGORY_BOND, classify, underlying_key
from dolpha.etf.collector import EtfBar, EtfListing, change_rates, collect_etfs, compute_stats


def _bar(day, close, value=1e9, nav=None):
    return EtfBar(date(2026, 1, day), close, close, close, close, 100, value, nav)


class ClassifyTest(SimpleTestCase):
    def test_leverage_inverse(self):
        c = classify("KODEX 200선물인버스2X", 3)
        self.assertTrue(c.is_leverage and c.is_inverse)
        self.assertTrue(classify("KODEX 레버리지", 3).is_leverage)
        self.assertFalse(classify("KODEX 2차전지산업", 2).is_leverage)

    def test_bond(self):
        self.assertTrue(classify("KODEX 머니마켓액티브", 7).is_bond)
        self.assertTrue(classify("아무이름", CATEGORY_BOND).is_bond)
        self.assertFalse(classify("KODEX 200", 1).is_bond)

    def test_underlying_key_groups_brands(self):
        self.assertEqual(underlying_key("KODEX 200"), underlying_key("TIGER 200"))
        self.assertEqual(underlying_key("TIGER 미국S&P500(H)"), underlying_key("ACE 미국S&P500"))


class StatsTest(SimpleTestCase):
    def test_compute_stats_uses_last_window(self):
        bars = [_bar(1, 100, value=1.0)] + [_bar(d, 100, value=10.0, nav=99) for d in range(2, 22)]
        stats = compute_stats(bars, window=20)
        self.assertEqual(stats.avg_trading_value, 10.0)
        self.assertAlmostEqual(stats.avg_premium_pct, (100 / 99 - 1) * 100)

    def test_empty(self):
        self.assertIsNone(compute_stats([]).avg_trading_value)

    def test_change_rates(self):
        rates = change_rates([_bar(1, 110), _bar(2, 99)], prev_close=100)
        self.assertAlmostEqual(rates[0], 0.1)
        self.assertAlmostEqual(rates[1], -0.1)
        self.assertEqual(change_rates([_bar(1, 110)], None), [0.0])


class DryRunTest(SimpleTestCase):
    def test_dry_run_never_saves(self):
        listings = [EtfListing("069500", "KODEX 200", 1, 100.0), EtfListing("000001", "X", 1, None)]
        with mock.patch.object(collector, "fetch_etf_listing", return_value=listings), \
             mock.patch.object(collector, "fetch_etf_bars", return_value=[_bar(1, 100)]), \
             mock.patch.object(collector, "save_etf_master") as save_master, \
             mock.patch.object(collector, "save_etf_bars") as save_bars:
            result = collect_etfs(date(2026, 1, 1), date(2026, 1, 2), codes=["069500"],
                                  dry_run=True, sleep_sec=0, log=lambda _m: None)
        save_master.assert_not_called()
        save_bars.assert_not_called()
        self.assertEqual(result["etfs"], 1)
        self.assertEqual(result["bars"], 1)
