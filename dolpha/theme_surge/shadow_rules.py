"""급등테마주 개선안 ①~③ 섀도 규칙 (research_theme_surge/REPORT.md 6.1~6.3).

모두 '기록 전용'이다. 결과는 ThemeEntrySignal.gate_flags["shadow_rules"] 에만 남고
진입 여부·주문 수량에는 어떤 영향도 주지 않는다(blocked 개념 자체가 없다).

    ① stop_distance: (현재가 − 눌림저점) / 현재가 > 3% 면 차단 대상
       chase:         현재가 / 전고점 − 1 > 1% 면 차단 대상
    ② sizing:        1차 100% + 1회 위험 0.4% 기준 가상 금액·수량 (비중 상한 20%)
    ③ time_window:   09:30 ≤ 판정 시각 < 11:00 이면 차단 대상

추가 KIS 호출 없이 이미 받은 현재가·분봉 판정값·사이클 잔고만 쓴다.
"""

from __future__ import annotations

import math
from datetime import time as time_cls

from .config import (
    SHADOW_BLOCK_WINDOW_END,
    SHADOW_BLOCK_WINDOW_START,
    SHADOW_CHASE_MAX_PCT,
    SHADOW_MAX_STOP_DISTANCE_PCT,
    SHADOW_SIZING_MAX_POSITION_PCT,
    SHADOW_SIZING_RISK_PCT,
)

SHADOW_RULE_KEYS = ("stop_distance", "chase", "time_window")
FLAGS_KEY = "shadow_rules"


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 3)


def stop_distance_pct(current_price: float, stop_price: float | None) -> float | None:
    if not stop_price or current_price <= 0 or stop_price >= current_price:
        return None
    return (current_price - stop_price) / current_price * 100.0


def chase_pct(current_price: float, prev_high: float | None) -> float | None:
    if not prev_high or prev_high <= 0 or current_price <= 0:
        return None
    return (current_price / prev_high - 1.0) * 100.0


def in_block_window(now_time: time_cls) -> bool:
    return SHADOW_BLOCK_WINDOW_START <= now_time < SHADOW_BLOCK_WINDOW_END


def virtual_position(
    current_price: float, stop_pct: float | None, capital: float | None
) -> dict:
    """② 1회 위험 0.4%·비중 상한 기준 가상 포지션. 계산 불가면 값이 None."""
    empty = {"risk_pct": SHADOW_SIZING_RISK_PCT, "cap_pct": SHADOW_SIZING_MAX_POSITION_PCT,
             "amount": None, "qty": None, "capped": None}
    if not capital or capital <= 0 or not stop_pct or current_price <= 0:
        return empty
    by_risk = capital * SHADOW_SIZING_RISK_PCT / stop_pct
    cap = capital * SHADOW_SIZING_MAX_POSITION_PCT / 100.0
    amount = min(by_risk, cap)
    qty = int(math.floor(amount / current_price))
    return {**empty, "amount": round(qty * current_price), "qty": qty, "capped": by_risk > cap}


def evaluate_shadow_rules(
    current_price: float,
    prev_high: float | None,
    stop_price: float | None,
    now_time: time_cls,
    capital: float | None,
) -> dict:
    """①~③ 섀도 판정 결과(gate_flags 저장용 dict). 값이 없으면 pass=None(판정 불가)."""
    stop_pct = stop_distance_pct(current_price, stop_price)
    chase = chase_pct(current_price, prev_high)
    checks = {
        "stop_distance": {
            "value": _round(stop_pct), "limit": SHADOW_MAX_STOP_DISTANCE_PCT,
            "pass": None if stop_pct is None else stop_pct <= SHADOW_MAX_STOP_DISTANCE_PCT,
        },
        "chase": {
            "value": _round(chase), "limit": SHADOW_CHASE_MAX_PCT,
            "pass": None if chase is None else chase <= SHADOW_CHASE_MAX_PCT,
        },
        "time_window": {
            "value": now_time.strftime("%H:%M"),
            "limit": f"{SHADOW_BLOCK_WINDOW_START:%H:%M}-{SHADOW_BLOCK_WINDOW_END:%H:%M}",
            "pass": not in_block_window(now_time),
        },
    }
    return {
        "mode": "shadow",
        "checks": checks,
        "would_block": [k for k in SHADOW_RULE_KEYS if checks[k]["pass"] is False],
        "sizing": virtual_position(current_price, stop_pct, capital),
    }
