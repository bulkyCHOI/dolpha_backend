"""다바스 박스 검출(dolpha.darvas.box_detector.detect_boxes) 단위 테스트.

봉 데이터는 (고가, 저가, 종가) 튜플로 표현한다.
"""

from django.test import SimpleTestCase

from dolpha.darvas.box_detector import (
    STATUS_ACTIVE,
    STATUS_BREAKDOWN,
    STATUS_BREAKOUT,
    TREND_DOWN,
    TREND_SIDEWAYS,
    TREND_UP,
    detect_boxes,
)
from dolpha.darvas.config import (
    CONFIRM_BARS,
    FIRST_BOX_LOOKBACK_BARS,
    MIN_BOX_HEIGHT_PCT,
    TREND_THRESHOLD_PCT,
)


def _series(bars):
    """(고가, 저가, 종가) 튜플 목록을 detect_boxes 입력 시퀀스 3개로 분해."""
    return (
        [b[0] for b in bars],
        [b[1] for b in bars],
        [b[2] for b in bars],
    )


def _run(bars):
    return detect_boxes(*_series(bars))


def _box_bars(top, bottom, ref_close=100.0):
    """상단 확정 + 하단 확정에 필요한 최소 봉열 (5봉).

    idx0: 상단봉 (고가 top), idx1: 저점봉 (저가 bottom),
    idx2~4: 저점 이후 3봉 (새 저점 없음). 이후 봉은 호출측이 덧붙인다.
    종가는 중심가(mid)에 머물러 활성 상태로 남는다.
    """
    spread = top - bottom
    mid = (top + bottom) / 2
    inner_high = top - spread / 4
    inner_low = bottom + spread / 4
    return [
        (top, min(mid, ref_close), ref_close),
        (inner_high, bottom, mid),
        (inner_high, inner_low, mid),
        (inner_high, inner_low, mid),
        (inner_high, inner_low, mid),
    ]


class DarvasBoxTopConfirmTests(SimpleTestCase):
    """상단(고점) 확정 규칙."""

    def test_top_requires_three_following_lower_bars(self):
        """뒤 3봉이 모두 고가 이하여야 상단 확정. 2봉 뒤 상향 돌파되면 그 봉이 상단 후보가 된다."""
        bars = [
            (100, 95, 98),   # 후보였으나 뒤 2봉 뒤에 101 돌파 -> 확정 안 됨
            (99, 96, 97),
        ] + _box_bars(top=101, bottom=94, ref_close=100)

        boxes = _run(bars)

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].start_idx, 2)
        self.assertEqual(boxes[0].top, 101)

    def test_top_bar_is_highest_high_of_box(self):
        """박스 상단은 확정된 상단봉의 고가다."""
        boxes = _run(_box_bars(top=100, bottom=94))

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].start_idx, 0)
        self.assertEqual(boxes[0].top, 100)


class DarvasBoxBottomConfirmTests(SimpleTestCase):
    """하단(저점) 확정 규칙."""

    def test_bottom_needs_confirm_bars_without_new_low(self):
        """저점 뒤 CONFIRM_BARS 봉 동안 저가를 깨지 않아야 하단 확정."""
        self.assertEqual(CONFIRM_BARS, 3)  # 이 테스트의 봉 수 전제

        bars = _box_bars(top=100, bottom=94)

        self.assertEqual(_run(bars[:4]), [])  # 저점 뒤 2봉만 있음 -> 미확정
        boxes = _run(bars[:5])                # 저점 뒤 3봉 -> 확정
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].bottom, 94)

    def test_top_breakout_before_bottom_confirmed_restarts_search(self):
        """하단 확정 전에 상단이 돌파되면 기존 박스를 버리고 돌파 봉부터 재탐색."""
        bars = [
            (105, 103, 104),  # 상단 후보 (뒤 3봉 고가 <= 105 로 확정)
            (104, 99, 100),   # 저점 후보 99
            (104, 100, 101),
            (103, 100.5, 102),
            (110, 107, 108),  # 하단 확정 전 상단 돌파 -> 재탐색 시작점
            (109, 104, 106),  # 새 상단 110 확정 뒤 3봉
            (108, 105, 107),
            (108, 106, 107),
            (108, 106.5, 107),  # 저점 104 (idx5) 확정
            (108, 105, 106),    # 활성 유지
        ]

        boxes = _run(bars)

        self.assertEqual(len(boxes), 1)
        box = boxes[0]
        self.assertEqual(box.start_idx, 4)
        self.assertEqual(box.top, 110)
        self.assertEqual(box.bottom, 104)
        self.assertEqual(box.status, STATUS_ACTIVE)


class DarvasBoxStatusTests(SimpleTestCase):
    """박스 종료 상태: 돌파 / 이탈 / 진행중."""

    def test_close_above_top_is_breakout(self):
        bars = _box_bars(top=100, bottom=94) + [(101, 97, 101)]

        boxes = _run(bars)

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].status, STATUS_BREAKOUT)
        self.assertEqual(boxes[0].end_idx, 5)

    def test_close_below_bottom_is_breakdown(self):
        bars = _box_bars(top=100, bottom=94) + [(99, 93, 93)]

        boxes = _run(bars)

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].status, STATUS_BREAKDOWN)
        self.assertEqual(boxes[0].end_idx, 5)

    def test_close_inside_box_is_active(self):
        bars = _box_bars(top=100, bottom=94) + [(99, 95, 97)]

        boxes = _run(bars)

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].status, STATUS_ACTIVE)
        self.assertEqual(boxes[0].end_idx, len(bars) - 1)

    def test_next_box_starts_at_breakout_bar(self):
        """돌파 후 다음 박스는 돌파 봉에서 다시 탐색한다. 두 번째 박스는 직전 박스 중심가 대비로 분류."""
        bars = _box_bars(top=100, bottom=94) + [
            (101, 99.5, 101),  # 돌파 봉 = 두 번째 박스 상단 후보 (고가 101)
            (100.5, 98.9, 100),  # 새 저점 98.9
            (100.5, 99.2, 100),
            (100.5, 99.3, 100),
            (100.5, 99.4, 100),  # 저점 확정
            (100.5, 99.5, 100),  # 활성 유지
        ]

        boxes = _run(bars)

        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0].status, STATUS_BREAKOUT)
        self.assertEqual(boxes[1].start_idx, 5)
        self.assertEqual(boxes[1].top, 101)
        self.assertEqual(boxes[1].status, STATUS_ACTIVE)
        # 직전 박스 중심가 97 대비 약 +3.04% -> 상승
        self.assertEqual(boxes[1].trend, TREND_UP)


class DarvasBoxTrendTests(SimpleTestCase):
    """상승 / 횡보 / 하락 분류 (TREND_THRESHOLD_PCT 경계)."""

    def test_config_assumptions(self):
        """아래 경계 테스트가 가정하는 설정값."""
        self.assertEqual(TREND_THRESHOLD_PCT, 3.0)
        self.assertEqual(MIN_BOX_HEIGHT_PCT, 2.0)
        self.assertEqual(FIRST_BOX_LOOKBACK_BARS, 20)

    def _first_box_trend(self, top, bottom):
        boxes = _run(_box_bars(top=top, bottom=bottom, ref_close=100.0))
        self.assertEqual(len(boxes), 1)
        return boxes[0].trend

    def test_change_exactly_at_up_threshold_is_up(self):
        """중심가 +3.0% 정확히 -> 상승 (경계 포함)."""
        self.assertEqual(self._first_box_trend(top=107, bottom=99), TREND_UP)

    def test_change_just_below_up_threshold_is_sideways(self):
        """중심가 +2.9% -> 횡보."""
        self.assertEqual(self._first_box_trend(top=106.3, bottom=99.5), TREND_SIDEWAYS)

    def test_change_exactly_at_down_threshold_is_down(self):
        """중심가 -3.0% 정확히 -> 하락 (경계 포함)."""
        self.assertEqual(self._first_box_trend(top=100, bottom=94), TREND_DOWN)

    def test_change_just_above_down_threshold_is_sideways(self):
        """중심가 -2.9% -> 횡보."""
        self.assertEqual(self._first_box_trend(top=100, bottom=94.2), TREND_SIDEWAYS)

    def test_first_box_compares_with_close_lookback_bars_before_top(self):
        """첫 박스는 상단봉 기준 FIRST_BOX_LOOKBACK_BARS 봉 전 종가와 비교한다.

        0~24봉은 고가가 단조 증가하는 봉이라 상단 후보가 되지 않는다.
        idx5(=25-20) 종가 100.2 대비 중심가 102 -> +1.8% 횡보.
        idx0 종가 99 대비였다면 +3.0% 상승이 되므로 기준 봉을 구분할 수 있다.
        """
        prefix_len = FIRST_BOX_LOOKBACK_BARS + 5
        self.assertEqual(prefix_len, 25)
        prefix = []
        for i in range(prefix_len):
            high = 100 + 0.1 * i
            close = 99.0 if i == 0 else (100.2 if i == 5 else 99.5)
            prefix.append((high, 99.0, close))
        bars = prefix + _box_bars(top=108, bottom=96, ref_close=102)

        boxes = _run(bars)

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].start_idx, prefix_len)
        self.assertEqual(boxes[0].trend, TREND_SIDEWAYS)


class DarvasBoxHeightTests(SimpleTestCase):
    """MIN_BOX_HEIGHT_PCT 미만 박스 제외."""

    def test_box_below_min_height_is_excluded(self):
        """박스 높이 0.5% (< 2.0%) -> 제외."""
        self.assertEqual(_run(_box_bars(top=100, bottom=99.5)), [])

    def test_box_at_min_height_is_kept(self):
        """박스 높이 정확히 2.0% -> 포함 (경계 포함)."""
        boxes = _run(_box_bars(top=100, bottom=98))

        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].height_pct, 2.0)


class DarvasBoxInputTests(SimpleTestCase):
    """입력 검증 및 빈 입력."""

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(detect_boxes([], [], []), [])

    def test_too_short_input_returns_empty_list(self):
        self.assertEqual(detect_boxes([100, 101], [99, 100], [99.5, 100.5]), [])

    def test_highs_lows_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            detect_boxes([100, 101, 102], [99, 100], [99, 100, 101])

    def test_closes_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            detect_boxes([100, 101, 102], [99, 100, 101], [99, 100])


class DarvasBottomExcludesTopBarTest(SimpleTestCase):
    def test_top_bar_long_tail_is_not_bottom(self):
        boxes = detect_boxes(
            [100, 99, 99, 99, 99, 99],
            [50, 95, 96, 96, 96, 96],
            [100, 97, 97, 97, 97, 97],
        )
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].bottom, 95)
