"""모멘텀 스코어 (종가 시퀀스, 시간 오름차순).

- weighted (기본): Σ w_k × R(k개월), 종가 > trend_ma일 이평일 때만 점수
- twelve_minus_one: R(12M) − R(1M)
- vol_adjusted: weighted 점수 / 연율화 변동성(vol_window일)
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from .settings_schema import (
    MOMENTUM_12_1,
    MOMENTUM_VOL_ADJUSTED,
    MOMENTUM_WEIGHTED,
    MomentumSettings,
)

PERIOD_BARS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252}
TRADING_DAYS_PER_YEAR = 252


def period_return(closes: Sequence[float], bars: int) -> Optional[float]:
    if len(closes) <= bars or closes[-1 - bars] <= 0:
        return None
    return closes[-1] / closes[-1 - bars] - 1


def above_trend(closes: Sequence[float], ma: int) -> bool:
    if ma <= 0:
        return True
    if len(closes) < ma:
        return False
    return closes[-1] > sum(closes[-ma:]) / ma


def annualized_vol(closes: Sequence[float], window: int) -> Optional[float]:
    if len(closes) <= window:
        return None
    recent = closes[-window - 1:]
    rets = [b / a - 1 for a, b in zip(recent, recent[1:]) if a > 0]
    if len(rets) < 2:
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var) * math.sqrt(TRADING_DAYS_PER_YEAR)


def weighted_score(closes: Sequence[float], weights: Sequence[tuple]) -> Optional[float]:
    total = 0.0
    for period, weight in weights:
        ret = period_return(closes, PERIOD_BARS[period])
        if ret is None:
            return None
        total += weight * ret
    return total


def twelve_minus_one(closes: Sequence[float]) -> Optional[float]:
    r12 = period_return(closes, PERIOD_BARS["12M"])
    r1 = period_return(closes, PERIOD_BARS["1M"])
    return None if r12 is None or r1 is None else r12 - r1


def momentum_score(closes: Sequence[float], s: MomentumSettings) -> Optional[float]:
    """점수가 없거나(데이터 부족) 추세 필터에서 탈락하면 None."""
    if not above_trend(closes, s.trend_ma):
        return None
    if s.method == MOMENTUM_WEIGHTED:
        return weighted_score(closes, s.weights)
    if s.method == MOMENTUM_12_1:
        return twelve_minus_one(closes)
    if s.method == MOMENTUM_VOL_ADJUSTED:
        score = weighted_score(closes, s.weights)
        vol = annualized_vol(closes, s.vol_window)
        if score is None or not vol:
            return None
        return score / vol
    raise ValueError(f"알 수 없는 모멘텀 방식: {s.method}")
