"""분할 진행 상태와 판정 (불변 상태 → 새 상태).

- 매수 분할: 현재가 ≤ 분할가이면 체결 대상. 금액 = 종목 예산 × 비중.
- 매도 분할: 현재가 ≥ 분할가이면 체결 대상. 수량 = 보유 × (이 분할 비중 / 남은 매도 비중 합).
  마지막 매도 분할은 전량. 매도가 한 번이라도 나면 그 라운드의 추가 매수는 하지 않는다.
- 손절: 종가 < 하단×(1-close_below_bottom_pct) → 다음 시가 전량, 장중 저가 ≤ 하단×(1-intraday_hard_pct) → 즉시 전량.
- 상단 돌파 후 잔량: 종가 < 상단×(1-breakout_trail_pct) 이면 다음 시가 전량.
- 시간 청산: 첫 매수 후 max_hold_days 거래일.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from .levels import leg_price
from .settings_schema import DarvasEtfSettings

EXIT_STOP_CLOSE = "stop_close"
EXIT_STOP_INTRADAY = "stop_intraday"
EXIT_BREAKOUT_TRAIL = "breakout_trail"
EXIT_TIME = "time"
EXIT_RANK = "rank"


@dataclass(frozen=True)
class LegFill:
    side: str        # BUY / SELL
    leg_no: int      # 0부터
    price: float
    qty: float


@dataclass(frozen=True)
class Round:
    """한 박스에서의 한 번의 분할매매 라운드."""
    box_key: str
    top: float
    bottom: float
    first_idx: int
    buys_done: tuple = ()
    sells_done: tuple = ()
    qty: float = 0.0
    cost: float = 0.0
    broke_out: bool = False

    @property
    def is_open(self) -> bool:
        return self.qty > 0

    @property
    def has_sold(self) -> bool:
        return bool(self.sells_done)


def new_round(box_key: str, top: float, bottom: float, idx: int) -> Round:
    return Round(box_key=box_key, top=top, bottom=bottom, first_idx=idx)


def buy_targets(r: Round, s: DarvasEtfSettings) -> list[tuple[int, float]]:
    if r.has_sold:
        return []
    return [(i, leg_price(r.top, r.bottom, leg, s.price_basis))
            for i, leg in enumerate(s.buy_legs) if i not in r.buys_done]


def sell_targets(r: Round, s: DarvasEtfSettings) -> list[tuple[int, float]]:
    if not r.is_open:
        return []
    return [(i, leg_price(r.top, r.bottom, leg, s.price_basis))
            for i, leg in enumerate(s.sell_legs) if i not in r.sells_done]


def apply_buy(r: Round, leg_no: int, price: float, budget: float, s: DarvasEtfSettings,
              cost_rate: float = 0.0) -> tuple[Round, LegFill]:
    amount = budget * s.buy_legs[leg_no].weight
    qty = amount / (price * (1 + cost_rate))
    fill = LegFill("BUY", leg_no, price, qty)
    return replace(r, buys_done=r.buys_done + (leg_no,), qty=r.qty + qty, cost=r.cost + amount), fill


def sell_qty(r: Round, leg_no: int, s: DarvasEtfSettings) -> float:
    remaining = [i for i in range(len(s.sell_legs)) if i not in r.sells_done]
    if remaining == [leg_no]:
        return r.qty
    total = sum(s.sell_legs[i].weight for i in remaining)
    return r.qty * s.sell_legs[leg_no].weight / total


def apply_sell(r: Round, leg_no: int, price: float, s: DarvasEtfSettings) -> tuple[Round, LegFill]:
    qty = sell_qty(r, leg_no, s)
    left = max(0.0, r.qty - qty)
    cost_left = r.cost * (left / r.qty) if r.qty else 0.0
    fill = LegFill("SELL", leg_no, price, qty)
    return replace(r, sells_done=r.sells_done + (leg_no,), qty=left, cost=cost_left), fill


def close_exit_reason(r: Round, close: float, idx: int, s: DarvasEtfSettings) -> Optional[str]:
    """종가 기준 청산 사유(다음 시가 전량 청산). 우선순위: 손절 > 돌파 추종 > 시간."""
    if not r.is_open:
        return None
    if close < r.bottom * (1 - s.stop.close_below_bottom_pct / 100):
        return EXIT_STOP_CLOSE
    if r.broke_out and close < r.top * (1 - s.stop.breakout_trail_pct / 100):
        return EXIT_BREAKOUT_TRAIL
    if s.stop.max_hold_days and idx - r.first_idx >= s.stop.max_hold_days:
        return EXIT_TIME
    return None


def intraday_stop_price(r: Round, s: DarvasEtfSettings) -> float:
    return r.bottom * (1 - s.stop.intraday_hard_pct / 100)


def mark_breakout(r: Round, close: float) -> Round:
    return replace(r, broke_out=True) if r.is_open and close > r.top and not r.broke_out else r
