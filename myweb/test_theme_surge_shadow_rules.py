"""개선안 ①~③ 섀도 규칙 테스트 — 기록만 하고 실제 진입·주문 동작은 바꾸지 않는다."""

from datetime import datetime, time
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase
from django.utils import timezone as tz

from dolpha.theme_surge.entry import EntryDecision
from dolpha.theme_surge.shadow_rules import evaluate_shadow_rules, virtual_position
from myweb.management.commands.theme_surge_shadow_report import (
    ShadowRound,
    count_blocked_signals,
    summarize_rounds,
)
from myweb.test_theme_surge_risk_gates import KST, _EngineFixture


class ShadowRuleUnitTests(SimpleTestCase):
    def test_all_rules_pass(self):
        r = evaluate_shadow_rules(10_050, 10_000, 9_800, time(11, 0), 100_000_000)
        self.assertEqual(r["would_block"], [])
        self.assertEqual(r["mode"], "shadow")

    def test_stop_distance_and_chase_flagged(self):
        r = evaluate_shadow_rules(10_150, 10_000, 9_800, time(13, 0), None)
        self.assertEqual(r["would_block"], ["stop_distance", "chase"])
        self.assertAlmostEqual(r["checks"]["stop_distance"]["value"], 3.448, places=3)
        self.assertAlmostEqual(r["checks"]["chase"]["value"], 1.5, places=3)

    def test_time_window_boundaries(self):
        for t, blocked in ((time(9, 29), False), (time(9, 30), True),
                           (time(10, 59), True), (time(11, 0), False)):
            r = evaluate_shadow_rules(10_000, None, None, t, None)
            self.assertEqual("time_window" in r["would_block"], blocked, t)

    def test_missing_values_are_undecided(self):
        r = evaluate_shadow_rules(10_000, None, None, time(13, 0), None)
        self.assertIsNone(r["checks"]["stop_distance"]["pass"])
        self.assertIsNone(r["checks"]["chase"]["pass"])
        self.assertIsNone(r["sizing"]["qty"])

    def test_virtual_sizing_risk_and_cap(self):
        # 손절폭 4% → 0.4%/4% = 10% 비중 (상한 미도달)
        s = virtual_position(10_000, 4.0, 100_000_000)
        self.assertEqual((s["qty"], s["amount"], s["capped"]), (1_000, 10_000_000, False))
        # 손절폭 1% → 40% 계산이지만 20% 상한
        s = virtual_position(10_000, 1.0, 100_000_000)
        self.assertEqual((s["qty"], s["capped"]), (2_000, True))


class ShadowReportTests(SimpleTestCase):
    def _sig(self, code, prev_high, blocked):
        return SimpleNamespace(user_id=1, date="d", stock_code=code, prev_high=prev_high,
                               gate_flags={"shadow_rules": {"would_block": blocked}})

    def test_count_dedups_and_skips_unrecorded(self):
        sigs = [self._sig("A", 100, ["chase"]), self._sig("A", 100, ["chase"]),
                self._sig("B", 50, ["chase", "time_window"]), self._sig("C", 10, []),
                SimpleNamespace(user_id=1, date="d", stock_code="D", prev_high=1, gate_flags={})]
        c = count_blocked_signals(sigs)
        self.assertEqual((c["total"], c["any"], c["chase"], c["time_window"], c["stop_distance"]),
                         (3, 2, 2, 1, 0))

    def test_summarize_splits_blocked_vs_passed(self):
        rows = [
            ShadowRound(-3.0, -300, -100, 1_000, 10_000, ("stop_distance",)),
            ShadowRound(2.0, 200, 400, 2_000, 10_000, ()),
            ShadowRound(1.0, 100, None, None, 10_000, ("time_window",)),
        ]
        s = summarize_rounds(rows, cost=0.0)
        self.assertEqual(s["all"]["n"], 3)
        self.assertEqual(s["by_rule"]["stop_distance"]["blocked"]["avg_pct"], -3.0)
        self.assertEqual(s["by_rule"]["stop_distance"]["passed"]["n"], 2)
        self.assertEqual(s["all_passed"]["pnl_sum"], 200)
        self.assertEqual((s["sizing"]["n"], s["sizing"]["virtual_pnl"], s["sizing"]["actual_pnl"]),
                         (2, 300, -100))


class ShadowDoesNotChangeTradingTests(_EngineFixture):
    """섀도 규칙에 모두 걸려도 진입 판정은 그대로여야 한다."""

    # 손절폭 6.4%·추격 1.5%(품질필터 2% 이내) → ①②가 모두 차단 대상
    _WIDE = EntryDecision(
        passed=True, reason="눌림 → 돌파", prev_high=10_000.0, pullback_low=9_500.0,
        pullback_pct=5.0, volume_ratio=2.0, has_pullback=True, has_breakout=True,
    )

    def _run(self, hour, minute, decision):
        from myweb.models import ThemeEntrySignal

        now = KST.localize(datetime.combine(tz.localdate(), time(hour, minute)))
        with patch("dolpha.theme_surge.check_theme_surge_entry", return_value=decision), \
                patch("dolpha.trading_engine.tz.localtime", return_value=now):
            passed = self.engine.check_theme_surge_entry(self.config, 10_150.0)
        return passed, ThemeEntrySignal.objects.filter(user=self.user).latest("checked_at")

    def test_signal_flagged_by_all_rules_still_enters(self):
        passed, signal = self._run(10, 0, self._WIDE)
        self.assertTrue(passed)
        self.assertTrue(signal.passed)
        self.assertEqual(signal.reason, "눌림 → 돌파")
        self.assertEqual(signal.gate_flags["shadow_rules"]["would_block"],
                         ["stop_distance", "chase", "time_window"])

    def test_block_reason_identical_with_and_without_shadow(self):
        with patch("dolpha.theme_surge.shadow_rules.evaluate_shadow_rules",
                   return_value={"would_block": []}):
            baseline = self.engine._theme_entry_context(self.config, 10_150.0, self._WIDE)
        shadowed = self.engine._theme_entry_context(self.config, 10_150.0, self._WIDE)
        self.assertEqual(baseline["block_reason"], shadowed["block_reason"])

    def test_shadow_error_does_not_block(self):
        with patch("dolpha.theme_surge.shadow_rules.evaluate_shadow_rules",
                   side_effect=RuntimeError("boom")):
            passed, signal = self._run(13, 0, self._WIDE)
        self.assertTrue(passed)
        self.assertIn("error", signal.gate_flags["shadow_rules"])

    def test_order_sizing_ignores_shadow_virtual_qty(self):
        """실제 주문 금액 산출은 gate_flags 를 읽지 않는다(섀도 가상 수량과 무관)."""
        import inspect
        from dolpha import trading_engine

        src = inspect.getsource(trading_engine.TradingEngine)
        self.assertNotIn('["sizing"]', src)
        self.assertNotIn("shadow_rules\"]", src)
