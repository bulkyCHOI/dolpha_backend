"""다바스 ETF 순수 로직 단위 테스트."""

from django.test import SimpleTestCase

from dolpha.darvas import Box
from dolpha.darvas.box_detector import STATUS_ACTIVE, STATUS_BREAKDOWN, TREND_DOWN
from dolpha.darvas_etf import legs as L
from dolpha.darvas_etf.levels import active_box_after, is_active_after, leg_price
from dolpha.darvas_etf.momentum import (
    above_trend, annualized_vol, momentum_score, period_return, twelve_minus_one,
)
from dolpha.darvas_etf.settings_schema import (
    MOMENTUM_12_1, MOMENTUM_VOL_ADJUSTED, BoxSettings, DarvasEtfSettings, Leg,
    MomentumSettings, SettingsError, UniverseSettings, parse_settings,
)
from dolpha.darvas_etf.universe import (
    EtfCandidate, exclusion_reason, filter_universe, rank_scores, select_targets,
)


def _cand(code, key="k", value=2e9, **kw):
    base = dict(code=code, name=code, underlying_key=key, is_leverage=False, is_inverse=False,
                is_bond=False, bar_count=300, avg_trading_value=value, avg_premium_pct=0.1)
    base.update(kw)
    return EtfCandidate(**base)


class SettingsTest(SimpleTestCase):
    def test_defaults_valid(self):
        s = parse_settings({})
        self.assertEqual(len(s.buy_legs), 4)
        self.assertEqual(len(s.sell_legs), 2)
        self.assertEqual(s.per_symbol_budget_krw, 3_000_000)

    def test_custom_legs(self):
        s = parse_settings({
            "buy_legs": [{"position_pct": 20, "weight": 0.5}, {"position_pct": 0, "weight": 0.5}],
            "sell_legs": [{"position_pct": 90, "weight": 1}],
        })
        self.assertEqual(s.buy_legs, (Leg(20, 0.5), Leg(0, 0.5)))

    def test_rejects_bad_weights_and_order(self):
        with self.assertRaises(SettingsError) as ctx:
            parse_settings({"buy_legs": [{"position_pct": 0, "weight": 0.5},
                                         {"position_pct": 10, "weight": 0.4}]})
        msg = str(ctx.exception)
        self.assertIn("비중 합", msg)
        self.assertIn("내림차순", msg)

    def test_rejects_overlap_and_deep_buy(self):
        with self.assertRaises(SettingsError):
            parse_settings({"sell_legs": [{"position_pct": 20, "weight": 1}]})
        with self.assertRaises(SettingsError):
            parse_settings({"price_basis": "bottom_pct",
                            "buy_legs": [{"position_pct": -5, "weight": 1}]})

    def test_rejects_unknown_method(self):
        with self.assertRaises(SettingsError):
            parse_settings({"momentum": {"method": "magic"}})


class MomentumTest(SimpleTestCase):
    def setUp(self):
        self.up = [100 * (1.001 ** i) for i in range(300)]

    def test_period_return(self):
        self.assertAlmostEqual(period_return([100, 110], 1), 0.1)
        self.assertIsNone(period_return([100], 1))

    def test_weighted_needs_12m(self):
        s = MomentumSettings()
        self.assertIsNone(momentum_score(self.up[:200], s))
        self.assertGreater(momentum_score(self.up, s), 0)

    def test_trend_filter(self):
        down = list(reversed(self.up))
        self.assertFalse(above_trend(down, 120))
        self.assertIsNone(momentum_score(down, MomentumSettings()))

    def test_alternatives(self):
        self.assertAlmostEqual(twelve_minus_one(self.up), 1.001 ** 252 - 1.001 ** 21)
        noisy = [p * (1.01 if i % 2 else 0.99) for i, p in enumerate(self.up)]
        self.assertGreater(annualized_vol(noisy, 60), 0)
        self.assertIsNotNone(momentum_score(noisy, MomentumSettings(method=MOMENTUM_VOL_ADJUSTED)))
        self.assertIsNotNone(momentum_score(self.up, MomentumSettings(method=MOMENTUM_12_1)))


class UniverseTest(SimpleTestCase):
    def test_exclusions(self):
        s = UniverseSettings()
        self.assertEqual(exclusion_reason(_cand("a", is_leverage=True), s), "leverage")
        self.assertEqual(exclusion_reason(_cand("a", is_bond=True), s), "bond")
        self.assertEqual(exclusion_reason(_cand("a", bar_count=100), s), "listing_days")
        self.assertEqual(exclusion_reason(_cand("a", value=5e8), s), "trading_value")
        self.assertEqual(exclusion_reason(_cand("a", avg_premium_pct=2.0), s), "premium")
        self.assertIsNone(exclusion_reason(_cand("a"), s))

    def test_dedupe_keeps_most_traded(self):
        kept = filter_universe([_cand("a", "200", 2e9), _cand("b", "200", 9e9), _cand("c", "x")],
                               UniverseSettings())
        self.assertEqual([c.code for c in kept], ["b", "c"])

    def test_rank_and_hysteresis(self):
        ranked = rank_scores({"a": 0.3, "b": 0.2, "c": 0.1, "d": None})
        self.assertEqual([r.code for r in ranked], ["a", "b", "c"])
        self.assertEqual(select_targets(ranked, held=[], top_n=1, hold_limit=2), {"a"})
        self.assertEqual(select_targets(ranked, held=["b", "c"], top_n=1, hold_limit=2), {"a", "b"})


class LevelsTest(SimpleTestCase):
    def test_leg_price(self):
        self.assertEqual(leg_price(110, 100, Leg(25, 1), "box_pct"), 102.5)
        self.assertAlmostEqual(leg_price(110, 100, Leg(-2, 1), "bottom_pct"), 98)

    def test_active_box_is_causal(self):
        box = Box(0, 20, 110, 100, STATUS_BREAKDOWN, confirm_idx=8)
        self.assertFalse(is_active_after(box, 7))
        self.assertTrue(is_active_after(box, 19))
        self.assertFalse(is_active_after(box, 20))
        s = BoxSettings()
        self.assertIs(active_box_after([box], 10, s), box)
        self.assertIsNone(active_box_after([box], 25, s))

    def test_box_filters(self):
        s = BoxSettings()
        narrow = Box(0, 5, 101, 100, STATUS_ACTIVE, confirm_idx=3)
        falling = Box(0, 5, 110, 100, STATUS_ACTIVE, trend=TREND_DOWN, confirm_idx=3)
        self.assertIsNone(active_box_after([narrow], 4, s))
        self.assertIsNone(active_box_after([falling], 4, s))


class LegsTest(SimpleTestCase):
    def setUp(self):
        self.s = DarvasEtfSettings()
        self.r = L.new_round("k", top=110, bottom=100, idx=0)

    def test_buy_then_sell_legs(self):
        targets = L.buy_targets(self.r, self.s)
        self.assertEqual([p for _, p in targets], [102.5, 101.0, 100.0, 99.8])
        r, _ = L.apply_buy(self.r, 0, 102.5, 1000, self.s)
        r, _ = L.apply_buy(r, 1, 101.0, 1000, self.s)
        self.assertEqual(len(L.buy_targets(r, self.s)), 2)
        held = r.qty
        r, fill = L.apply_sell(r, 0, 105, self.s)
        self.assertAlmostEqual(fill.qty, held / 2)
        self.assertEqual(L.buy_targets(r, self.s), [])  # 매도 후 추가 매수 없음
        r, fill = L.apply_sell(r, 1, 109.5, self.s)
        self.assertAlmostEqual(fill.qty, held / 2)
        self.assertFalse(r.is_open)

    def test_exit_reasons(self):
        r, _ = L.apply_buy(self.r, 0, 102.5, 1000, self.s)
        self.assertIsNone(L.close_exit_reason(r, 99, 1, self.s))
        self.assertEqual(L.close_exit_reason(r, 96.9, 1, self.s), L.EXIT_STOP_CLOSE)
        self.assertEqual(L.close_exit_reason(r, 101, 60, self.s), L.EXIT_TIME)
        r = L.mark_breakout(r, 111)
        self.assertEqual(L.close_exit_reason(r, 107, 2, self.s), L.EXIT_BREAKOUT_TRAIL)
        self.assertAlmostEqual(L.intraday_stop_price(r, self.s), 94)
