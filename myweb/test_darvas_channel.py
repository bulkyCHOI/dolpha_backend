"""다바스 채널 검출(dolpha.darvas.channel_detector.detect_channels) 단위 테스트.

봉 데이터는 (고가, 저가, 종가) 튜플로 표현한다. 고가/저가는 종가 ±1 로 둔다.
"""

from django.test import SimpleTestCase

from dolpha.darvas.channel_detector import (
    STATUS_ACTIVE,
    STATUS_BREAKDOWN,
    STATUS_BREAKOUT,
    TREND_DOWN,
    TREND_SIDEWAYS,
    TREND_UP,
    classify_slope,
    detect_channels,
)
from dolpha.darvas.config import (
    CHANNEL_MAX_WIDTH_PCT,
    CHANNEL_MIN_BARS,
    CHANNEL_TREND_THRESHOLD_PCT,
)


def _bars_from_closes(closes):
    return [(c + 1, c - 1, c) for c in closes]


def _run(closes):
    bars = _bars_from_closes(closes)
    return detect_channels(
        [b[0] for b in bars],
        [b[1] for b in bars],
        [b[2] for b in bars],
    )


def _linear(start, step, n):
    return [start + step * i for i in range(n)]


def _zigzag(center, amplitude, n):
    return [center + (amplitude if i % 2 else -amplitude) for i in range(n)]


class DarvasChannelTrendTests(SimpleTestCase):
    """중심선 기울기에 따른 상승/횡보/하락 분류."""

    def test_rising_closes_classified_as_up(self):
        channels = _run(_linear(100.0, 0.5, 40))

        self.assertEqual(len(channels), 1)
        self.assertEqual(channels[0].trend, TREND_UP)
        self.assertEqual(channels[0].status, STATUS_ACTIVE)
        self.assertEqual(channels[0].end_idx, 39)

    def test_falling_closes_classified_as_down(self):
        channels = _run(_linear(100.0, -0.5, 40))

        self.assertEqual(len(channels), 1)
        self.assertEqual(channels[0].trend, TREND_DOWN)
        self.assertEqual(channels[0].status, STATUS_ACTIVE)

    def test_flat_closes_classified_as_sideways(self):
        channels = _run(_zigzag(100.0, 1.0, 40))

        self.assertEqual(len(channels), 1)
        self.assertEqual(channels[0].trend, TREND_SIDEWAYS)
        self.assertEqual(channels[0].status, STATUS_ACTIVE)

    def test_classify_slope_uses_symmetric_threshold(self):
        self.assertEqual(classify_slope(CHANNEL_TREND_THRESHOLD_PCT), TREND_UP)
        self.assertEqual(classify_slope(-CHANNEL_TREND_THRESHOLD_PCT), TREND_DOWN)
        self.assertEqual(classify_slope(CHANNEL_TREND_THRESHOLD_PCT - 0.1), TREND_SIDEWAYS)


class DarvasChannelBreakTests(SimpleTestCase):
    """채널 이탈 시 종료와 이탈 봉 제외."""

    def test_close_above_upper_ends_channel_as_breakout(self):
        closes = _zigzag(100.0, 1.0, 30) + [120.0]

        channels = _run(closes)

        self.assertEqual(len(channels), 1)
        self.assertEqual(channels[0].status, STATUS_BREAKOUT)
        self.assertEqual(channels[0].end_idx, 30)

    def test_breakout_bar_is_excluded_from_channel_fit(self):
        """이탈 봉의 고가(121)가 채널 상단을 끌어올리면 안 된다."""
        closes = _zigzag(100.0, 1.0, 30) + [120.0]

        channel = _run(closes)[0]

        self.assertLess(channel.fit.upper_at(30), 105.0)

    def test_close_below_lower_ends_channel_as_breakdown(self):
        closes = _zigzag(100.0, 1.0, 30) + [80.0]

        channels = _run(closes)

        self.assertEqual(len(channels), 1)
        self.assertEqual(channels[0].status, STATUS_BREAKDOWN)
        self.assertEqual(channels[0].end_idx, 30)

    def test_channel_shorter_than_min_bars_is_not_detected(self):
        self.assertEqual(_run(_zigzag(100.0, 1.0, CHANNEL_MIN_BARS - 1)), [])


class DarvasChannelInputTests(SimpleTestCase):
    """입력 검증."""

    def test_mismatched_lengths_raise_value_error(self):
        with self.assertRaises(ValueError):
            detect_channels([101.0, 102.0], [99.0], [100.0, 101.0])


class ChannelWidthExpiryTest(SimpleTestCase):
    def test_width_expired_channel_excludes_spike_bar(self):
        n = 30
        highs = [101.0] * n + [130.0]
        lows = [99.0] * n + [99.0]
        closes = [100.0] * n + [100.0]
        channels = detect_channels(highs, lows, closes)
        self.assertGreaterEqual(len(channels), 1)
        first = channels[0]
        self.assertLessEqual(first.fit.width_pct_at(first.end_idx), CHANNEL_MAX_WIDTH_PCT)
