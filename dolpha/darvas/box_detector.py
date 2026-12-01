"""다바스 박스 검출.

1. 상단: 직전 박스 이후 최고가를 찍은 봉 뒤로 CONFIRM_BARS 봉 동안 그 고가를 넘지 못하면 확정.
2. 하단: 상단 확정 이후 최저가 뒤로 CONFIRM_BARS 봉 동안 그 저가를 깨지 않으면 확정.
   하단 확정 전에 상단이 돌파되면 박스를 버리고 새 고점부터 다시 찾는다.
3. 종가가 상단 위(돌파) 또는 하단 아래(이탈)로 마감하면 박스 종료.

분류: 직전 박스 대비 중심가 변화율로 up / sideways / down 을 매긴다.
"""

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

from .config import (
    CONFIRM_BARS,
    FIRST_BOX_LOOKBACK_BARS,
    MIN_BOX_HEIGHT_PCT,
    TREND_THRESHOLD_PCT,
)

TREND_UP = "up"
TREND_SIDEWAYS = "sideways"
TREND_DOWN = "down"

STATUS_ACTIVE = "active"
STATUS_BREAKOUT = "breakout"
STATUS_BREAKDOWN = "breakdown"


@dataclass(frozen=True)
class Box:
    start_idx: int
    end_idx: int
    top: float
    bottom: float
    status: str
    trend: str = TREND_SIDEWAYS
    confirm_idx: int = -1        # 하단이 확정된 봉 (이 봉 종가부터 박스를 알 수 있다)

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height_pct(self) -> float:
        return (self.top - self.bottom) / self.top * 100


def _find_top(highs: Sequence[float], start: int, confirm: int) -> Optional[int]:
    """start 이후 최고가가 confirm 봉 동안 유지된 첫 봉 인덱스."""
    running_max_idx = start
    for t in range(start, len(highs) - confirm):
        if highs[t] >= highs[running_max_idx]:
            running_max_idx = t
        if t != running_max_idx:
            continue
        if all(highs[t + k] <= highs[t] for k in range(1, confirm + 1)):
            return t
    return None


def _find_bottom(
    highs: Sequence[float], lows: Sequence[float], top_idx: int, confirm: int
) -> Tuple[Optional[int], int]:
    """(하단 봉 인덱스, 확정 봉 인덱스). 상단이 먼저 돌파되면 (None, 돌파 봉)."""
    top = highs[top_idx]
    # 상단 봉 자신의 저가는 제외한다 (긴 아래꼬리가 하단을 왜곡하지 않도록)
    low_idx = None
    for j in range(top_idx + 1, len(highs)):
        if highs[j] > top:
            return None, j
        if low_idx is None or lows[j] < lows[low_idx]:
            low_idx = j
        if j - low_idx >= confirm:
            return low_idx, j
    return None, len(highs)


def _find_exit(
    closes: Sequence[float], from_idx: int, top: float, bottom: float
) -> Tuple[int, str]:
    for k in range(from_idx, len(closes)):
        if closes[k] > top:
            return k, STATUS_BREAKOUT
        if closes[k] < bottom:
            return k, STATUS_BREAKDOWN
    return len(closes) - 1, STATUS_ACTIVE


def _classify(change_pct: float) -> str:
    if change_pct >= TREND_THRESHOLD_PCT:
        return TREND_UP
    if change_pct <= -TREND_THRESHOLD_PCT:
        return TREND_DOWN
    return TREND_SIDEWAYS


def _with_trends(boxes: List[Box], closes: Sequence[float]) -> List[Box]:
    result: List[Box] = []
    for i, box in enumerate(boxes):
        if i == 0:
            ref_idx = max(0, box.start_idx - FIRST_BOX_LOOKBACK_BARS)
            ref = closes[ref_idx]
        else:
            ref = boxes[i - 1].mid
        change_pct = (box.mid - ref) / ref * 100 if ref else 0.0
        result.append(replace(box, trend=_classify(change_pct)))
    return result


def detect_boxes(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    confirm: int = CONFIRM_BARS,
) -> List[Box]:
    """고가/저가/종가 시퀀스(시간 오름차순)에서 다바스 박스 목록을 반환."""
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs/lows/closes 길이가 다릅니다")

    boxes: List[Box] = []
    i = 0
    while i < len(highs):
        top_idx = _find_top(highs, i, confirm)
        if top_idx is None:
            break
        bottom_idx, confirm_idx = _find_bottom(highs, lows, top_idx, confirm)
        if bottom_idx is None:
            i = confirm_idx
            continue
        top, bottom = highs[top_idx], lows[bottom_idx]
        end_idx, status = _find_exit(closes, confirm_idx + 1, top, bottom)
        box = Box(top_idx, end_idx, top, bottom, status, confirm_idx=confirm_idx)
        if box.height_pct >= MIN_BOX_HEIGHT_PCT:
            boxes.append(box)
        if status == STATUS_ACTIVE:
            break
        i = end_idx
    return _with_trends(boxes, closes)
