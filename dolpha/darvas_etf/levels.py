"""박스 선택과 분할 가격 환산."""

from __future__ import annotations

from typing import Optional, Sequence

from dolpha.darvas import Box
from dolpha.darvas.box_detector import STATUS_ACTIVE

from .settings_schema import PRICE_BASIS_BOX_PCT, BoxSettings, Leg


def is_active_after(box: Box, idx: int) -> bool:
    """idx 봉 종가까지의 정보로 이 박스가 확정돼 있고 아직 끝나지 않았는가."""
    if box.confirm_idx > idx:
        return False
    return box.status == STATUS_ACTIVE or box.end_idx > idx


def is_tradable(box: Box, s: BoxSettings) -> bool:
    return s.min_height_pct <= box.height_pct <= s.max_height_pct and box.trend in s.trends


def active_box_after(boxes: Sequence[Box], idx: int, s: BoxSettings) -> Optional[Box]:
    """idx 종가 기준 매수 가능한 박스(확정·진행 중·폭/추세 조건 충족). 없으면 None."""
    for box in reversed(boxes):
        if box.confirm_idx > idx:
            continue
        return box if is_active_after(box, idx) and is_tradable(box, s) else None
    return None


def box_key(box: Box) -> str:
    return f"{box.start_idx}:{box.top:g}"


def leg_price(top: float, bottom: float, leg: Leg, basis: str) -> float:
    if basis == PRICE_BASIS_BOX_PCT:
        return bottom + (top - bottom) * leg.position_pct / 100
    return bottom * (1 + leg.position_pct / 100)
