"""기울어진 평행 채널 검출.

수평 박스는 추세 구간을 표현하지 못하므로, 박스를 추세 방향으로 기울인다.

1. 중심선: 구간 종가의 최소제곱 회귀선.
2. 상단/하단: 중심선과 평행하게, 고가의 최대 이탈·저가의 최대 이탈에 닿도록 긋는다.
3. 시작 후 MIN_BARS 봉이 쌓이면 채널 확정. 이후 매 봉, "전일까지의 채널"을 오늘로
   연장한 선 대비 종가가 BREAK_TOL_PCT 이상 벗어나면 채널 종료(미래 참조 없음).
4. 분류: 중심선 기울기를 20봉당 변화율(%)로 환산해 up / sideways / down.
"""

from dataclasses import dataclass
from typing import List, Sequence

from .config import (
    CHANNEL_BREAK_TOL_PCT,
    CHANNEL_MAX_BARS,
    CHANNEL_MAX_WIDTH_PCT,
    CHANNEL_MIN_BARS,
    CHANNEL_SLOPE_BARS,
    CHANNEL_TREND_THRESHOLD_PCT,
)

TREND_UP = "up"
TREND_SIDEWAYS = "sideways"
TREND_DOWN = "down"

STATUS_ACTIVE = "active"
STATUS_BREAKOUT = "breakout"
STATUS_BREAKDOWN = "breakdown"
STATUS_EXPIRED = "expired"


@dataclass(frozen=True)
class ChannelFit:
    """start_idx 기준 직선: mid(i) = intercept + slope × (i − start_idx)."""

    start_idx: int
    slope: float
    intercept: float
    upper_off: float
    lower_off: float

    def mid_at(self, i: int) -> float:
        return self.intercept + self.slope * (i - self.start_idx)

    def upper_at(self, i: int) -> float:
        return self.mid_at(i) + self.upper_off

    def lower_at(self, i: int) -> float:
        return self.mid_at(i) - self.lower_off

    def width_pct_at(self, i: int) -> float:
        mid = self.mid_at(i)
        return (self.upper_off + self.lower_off) / mid * 100 if mid > 0 else float("inf")

    def slope_pct_at(self, i: int) -> float:
        """CHANNEL_SLOPE_BARS 봉당 중심선 변화율(%)."""
        mid = self.mid_at(i)
        return self.slope * CHANNEL_SLOPE_BARS / mid * 100 if mid > 0 else 0.0


@dataclass(frozen=True)
class Channel:
    fit: ChannelFit
    end_idx: int
    confirm_idx: int
    status: str
    trend: str

    @property
    def start_idx(self) -> int:
        return self.fit.start_idx


def classify_slope(slope_pct: float) -> str:
    if slope_pct >= CHANNEL_TREND_THRESHOLD_PCT:
        return TREND_UP
    if slope_pct <= -CHANNEL_TREND_THRESHOLD_PCT:
        return TREND_DOWN
    return TREND_SIDEWAYS


def fit_channel(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], start: int, end: int
) -> ChannelFit:
    """[start, end] 구간(양끝 포함)의 평행 채널."""
    n = end - start + 1
    if n < 2:
        raise ValueError("채널 적합에는 최소 2봉이 필요합니다")
    xs = range(n)
    mean_x = (n - 1) / 2
    mean_y = sum(closes[start : end + 1]) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    cov = sum((x - mean_x) * (closes[start + x] - mean_y) for x in xs)
    slope = cov / var_x
    intercept = mean_y - slope * mean_x
    upper_off = max(highs[start + x] - (intercept + slope * x) for x in xs)
    lower_off = max((intercept + slope * x) - lows[start + x] for x in xs)
    return ChannelFit(start, slope, intercept, max(upper_off, 0.0), max(lower_off, 0.0))


def _break_status(close: float, fit: ChannelFit, i: int) -> str:
    tol = 1 + CHANNEL_BREAK_TOL_PCT / 100
    if close > fit.upper_at(i) * tol:
        return STATUS_BREAKOUT
    if close < fit.lower_at(i) / tol:
        return STATUS_BREAKDOWN
    return ""


def detect_channels(
    highs: Sequence[float], lows: Sequence[float], closes: Sequence[float]
) -> List[Channel]:
    """고가/저가/종가(시간 오름차순)에서 연속된 평행 채널 목록을 반환."""
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs/lows/closes 길이가 다릅니다")

    n = len(closes)
    channels: List[Channel] = []
    start = 0
    while start + CHANNEL_MIN_BARS <= n:
        confirm = start + CHANNEL_MIN_BARS - 1
        fit = fit_channel(highs, lows, closes, start, confirm)
        if fit.width_pct_at(confirm) > CHANNEL_MAX_WIDTH_PCT:
            start += 1
            continue

        end, status = n - 1, STATUS_ACTIVE
        excludes_end = False  # 종료 봉이 채널 밖으로 나간 봉이면 최종 적합에서 뺀다
        for t in range(confirm + 1, n):
            status = _break_status(closes[t], fit, t)
            if status:
                end, excludes_end = t, True
                break
            if t - start + 1 >= CHANNEL_MAX_BARS:
                end, status = t, STATUS_EXPIRED
                break
            refit = fit_channel(highs, lows, closes, start, t)
            # 새 극단값을 흡수하며 채널이 계속 넓어지면 더 이상 같은 채널로 보지 않는다
            if refit.width_pct_at(t) > CHANNEL_MAX_WIDTH_PCT:
                end, status, excludes_end = t, STATUS_EXPIRED, True
                break
            fit = refit
        else:
            status = STATUS_ACTIVE

        last_inside = end - 1 if excludes_end else end
        final = fit_channel(highs, lows, closes, start, max(last_inside, confirm))
        channels.append(
            Channel(final, end, confirm, status, classify_slope(final.slope_pct_at(confirm)))
        )
        if status == STATUS_ACTIVE:
            break
        start = end if excludes_end else end + 1
    return channels
