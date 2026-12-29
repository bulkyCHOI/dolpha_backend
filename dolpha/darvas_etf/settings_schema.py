"""다바스 ETF 설정 스키마와 검증."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

PRICE_BASIS_BOX_PCT = "box_pct"        # 박스 내 위치 % (0=하단, 100=상단)
PRICE_BASIS_BOTTOM_PCT = "bottom_pct"  # 하단 대비 %
PRICE_BASES = (PRICE_BASIS_BOX_PCT, PRICE_BASIS_BOTTOM_PCT)

MOMENTUM_WEIGHTED = "weighted"
MOMENTUM_12_1 = "twelve_minus_one"
MOMENTUM_VOL_ADJUSTED = "vol_adjusted"
MOMENTUM_METHODS = (MOMENTUM_WEIGHTED, MOMENTUM_12_1, MOMENTUM_VOL_ADJUSTED)

EXCLUDE_KINDS = ("leverage", "inverse", "bond")
WEIGHT_SUM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Leg:
    position_pct: float
    weight: float


@dataclass(frozen=True)
class MomentumSettings:
    method: str = MOMENTUM_WEIGHTED
    weights: tuple = (("1M", 0.2), ("3M", 0.3), ("6M", 0.3), ("12M", 0.2))
    trend_ma: int = 120
    vol_window: int = 60


@dataclass(frozen=True)
class UniverseSettings:
    min_trading_value: float = 1_000_000_000
    min_listing_days: int = 252
    exclude: tuple = EXCLUDE_KINDS
    max_premium_pct: float = 1.0


@dataclass(frozen=True)
class BoxSettings:
    confirm_bars: int = 3
    min_height_pct: float = 3.0
    max_height_pct: float = 20.0
    trends: tuple = ("sideways", "up")


@dataclass(frozen=True)
class StopSettings:
    close_below_bottom_pct: float = 3.0
    intraday_hard_pct: float = 6.0
    max_hold_days: int = 60
    breakout_trail_pct: float = 2.0  # 상단 돌파 후 잔량: 종가 < 상단×(1-이 값%) 이면 청산


@dataclass(frozen=True)
class DarvasEtfSettings:
    enabled: bool = False
    shadow_mode: bool = True
    top_n: int = 20
    hold_rank_limit: int = 30
    out_of_rank_max_weeks: int = 4
    momentum: MomentumSettings = field(default_factory=MomentumSettings)
    universe: UniverseSettings = field(default_factory=UniverseSettings)
    box: BoxSettings = field(default_factory=BoxSettings)
    buy_legs: tuple = (Leg(25, 0.25), Leg(10, 0.25), Leg(0, 0.25), Leg(-2, 0.25))
    sell_legs: tuple = (Leg(50, 0.5), Leg(95, 0.5))
    price_basis: str = PRICE_BASIS_BOX_PCT
    stop: StopSettings = field(default_factory=StopSettings)
    per_symbol_max_krw: int = 3_000_000
    total_max_krw: int = 30_000_000
    max_concurrent_symbols: int = 10
    reentry_same_box: bool = True
    reentry_cooldown_days: int = 3

    @property
    def per_symbol_budget_krw(self) -> float:
        return min(self.per_symbol_max_krw, self.total_max_krw / self.max_concurrent_symbols)


class SettingsError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def parse_settings(raw: Mapping[str, Any] | None) -> DarvasEtfSettings:
    """dict(JSON) → 검증된 설정. 빠진 키는 기본값. 오류는 모아서 SettingsError."""
    raw = dict(raw or {})
    errors: list[str] = []
    default = DarvasEtfSettings()
    try:
        settings = DarvasEtfSettings(
            enabled=bool(raw.get("enabled", default.enabled)),
            shadow_mode=bool(raw.get("shadow_mode", default.shadow_mode)),
            top_n=int(raw.get("top_n", default.top_n)),
            hold_rank_limit=int(raw.get("hold_rank_limit", default.hold_rank_limit)),
            out_of_rank_max_weeks=int(raw.get("out_of_rank_max_weeks", default.out_of_rank_max_weeks)),
            momentum=_momentum(raw.get("momentum") or {}),
            universe=_universe(raw.get("universe") or {}),
            box=_box(raw.get("box") or {}),
            buy_legs=_legs(raw["buy_legs"]) if "buy_legs" in raw else default.buy_legs,
            sell_legs=_legs(raw["sell_legs"]) if "sell_legs" in raw else default.sell_legs,
            price_basis=str(raw.get("price_basis", default.price_basis)),
            stop=_stop(raw.get("stop") or {}),
            per_symbol_max_krw=int(raw.get("per_symbol_max_krw", default.per_symbol_max_krw)),
            total_max_krw=int(raw.get("total_max_krw", default.total_max_krw)),
            max_concurrent_symbols=int(raw.get("max_concurrent_symbols", default.max_concurrent_symbols)),
            reentry_same_box=bool((raw.get("reentry") or {}).get("same_box", default.reentry_same_box)),
            reentry_cooldown_days=int((raw.get("reentry") or {}).get("cooldown_days", default.reentry_cooldown_days)),
        )
    except (TypeError, ValueError, KeyError) as exc:
        raise SettingsError([f"형식 오류: {exc}"]) from exc
    errors.extend(validate(settings))
    if errors:
        raise SettingsError(errors)
    return settings


def validate(s: DarvasEtfSettings) -> list[str]:
    errors: list[str] = []
    if s.top_n < 1:
        errors.append("top_n은 1 이상이어야 합니다")
    if s.hold_rank_limit < s.top_n:
        errors.append("hold_rank_limit은 top_n 이상이어야 합니다")
    if s.price_basis not in PRICE_BASES:
        errors.append(f"price_basis는 {PRICE_BASES} 중 하나여야 합니다")
    if s.momentum.method not in MOMENTUM_METHODS:
        errors.append(f"momentum.method는 {MOMENTUM_METHODS} 중 하나여야 합니다")
    unknown = set(s.universe.exclude) - set(EXCLUDE_KINDS)
    if unknown:
        errors.append(f"universe.exclude에 알 수 없는 값: {sorted(unknown)}")
    if not 0 < s.box.min_height_pct < s.box.max_height_pct:
        errors.append("box 최소/최대 폭이 올바르지 않습니다")
    errors.extend(_validate_legs(s.buy_legs, "buy_legs", descending=True))
    errors.extend(_validate_legs(s.sell_legs, "sell_legs", descending=False))
    if s.buy_legs and s.sell_legs:
        if max(l.position_pct for l in s.buy_legs) >= min(l.position_pct for l in s.sell_legs):
            errors.append("매수 최고 위치는 매도 최저 위치보다 낮아야 합니다")
        lowest_buy = min(l.position_pct for l in s.buy_legs)
        if _max_below_bottom_pct(lowest_buy, s) >= s.stop.close_below_bottom_pct:
            errors.append("최하단 매수가가 종가 손절선 이하일 수 있습니다")
    if s.per_symbol_max_krw <= 0 or s.total_max_krw <= 0 or s.max_concurrent_symbols < 1:
        errors.append("투입 한도는 양수여야 합니다")
    return errors


def _max_below_bottom_pct(position_pct: float, s: DarvasEtfSettings) -> float:
    """매수 위치가 하단보다 최대 몇 % 아래인지. 박스 % 기준은 최대 박스 폭으로 환산."""
    below = max(0.0, -position_pct)
    if s.price_basis == PRICE_BASIS_BOX_PCT:
        return below / 100 * s.box.max_height_pct
    return below


def _validate_legs(legs: tuple, name: str, descending: bool) -> list[str]:
    if not legs:
        return [f"{name}는 1개 이상이어야 합니다"]
    errors = []
    if any(l.weight <= 0 for l in legs):
        errors.append(f"{name} 비중은 0보다 커야 합니다")
    if abs(sum(l.weight for l in legs) - 1.0) > WEIGHT_SUM_TOLERANCE:
        errors.append(f"{name} 비중 합은 1이어야 합니다")
    prices = [l.position_pct for l in legs]
    ordered = all(a > b for a, b in zip(prices, prices[1:])) if descending else \
        all(a < b for a, b in zip(prices, prices[1:]))
    if not ordered:
        errors.append(f"{name} 위치는 {'내림' if descending else '오름'}차순이어야 합니다")
    return errors


def _legs(raw) -> tuple:
    return tuple(Leg(float(x["position_pct"]), float(x["weight"])) for x in raw)


def _momentum(raw: Mapping) -> MomentumSettings:
    d = MomentumSettings()
    weights = tuple((str(k), float(v)) for k, v in raw["weights"].items()) if "weights" in raw else d.weights
    return MomentumSettings(
        method=str(raw.get("method", d.method)), weights=weights,
        trend_ma=int(raw.get("trend_ma", d.trend_ma)), vol_window=int(raw.get("vol_window", d.vol_window)),
    )


def _universe(raw: Mapping) -> UniverseSettings:
    d = UniverseSettings()
    return UniverseSettings(
        min_trading_value=float(raw.get("min_trading_value", d.min_trading_value)),
        min_listing_days=int(raw.get("min_listing_days", d.min_listing_days)),
        exclude=tuple(raw.get("exclude", d.exclude)),
        max_premium_pct=float(raw.get("max_premium_pct", d.max_premium_pct)),
    )


def _box(raw: Mapping) -> BoxSettings:
    d = BoxSettings()
    return BoxSettings(
        confirm_bars=int(raw.get("confirm_bars", d.confirm_bars)),
        min_height_pct=float(raw.get("min_height_pct", d.min_height_pct)),
        max_height_pct=float(raw.get("max_height_pct", d.max_height_pct)),
        trends=tuple(raw.get("trends", d.trends)),
    )


def _stop(raw: Mapping) -> StopSettings:
    d = StopSettings()
    return StopSettings(
        close_below_bottom_pct=float(raw.get("close_below_bottom_pct", d.close_below_bottom_pct)),
        intraday_hard_pct=float(raw.get("intraday_hard_pct", d.intraday_hard_pct)),
        max_hold_days=int(raw.get("max_hold_days", d.max_hold_days)),
        breakout_trail_pct=float(raw.get("breakout_trail_pct", d.breakout_trail_pct)),
    )
