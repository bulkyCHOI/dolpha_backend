"""유니버스 필터·중복 지수 정리·상위 N 선정(보유 종목 히스테리시스)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from .settings_schema import UniverseSettings


@dataclass(frozen=True)
class EtfCandidate:
    code: str
    name: str
    underlying_key: str
    is_leverage: bool
    is_inverse: bool
    is_bond: bool
    bar_count: int
    avg_trading_value: Optional[float]
    avg_premium_pct: Optional[float]


@dataclass(frozen=True)
class Ranked:
    code: str
    rank: int
    score: float


def exclusion_reason(c: EtfCandidate, s: UniverseSettings) -> Optional[str]:
    flags = {"leverage": c.is_leverage, "inverse": c.is_inverse, "bond": c.is_bond}
    for kind in s.exclude:
        if flags.get(kind):
            return kind
    if c.bar_count < s.min_listing_days:
        return "listing_days"
    if c.avg_trading_value is None or c.avg_trading_value < s.min_trading_value:
        return "trading_value"
    if c.avg_premium_pct is not None and c.avg_premium_pct > s.max_premium_pct:
        return "premium"
    return None


def filter_universe(candidates: Iterable[EtfCandidate], s: UniverseSettings) -> list[EtfCandidate]:
    """필터 통과 후 같은 underlying_key는 거래대금 1위만 남긴다."""
    best: dict[str, EtfCandidate] = {}
    for c in candidates:
        if exclusion_reason(c, s):
            continue
        key = c.underlying_key or c.code
        cur = best.get(key)
        if cur is None or (c.avg_trading_value or 0) > (cur.avg_trading_value or 0):
            best[key] = c
    return sorted(best.values(), key=lambda c: c.code)


def rank_scores(scores: dict[str, Optional[float]]) -> list[Ranked]:
    valid = sorted(((code, sc) for code, sc in scores.items() if sc is not None),
                   key=lambda x: (-x[1], x[0]))
    return [Ranked(code, i, sc) for i, (code, sc) in enumerate(valid, start=1)]


def select_targets(ranked: Sequence[Ranked], held: Iterable[str], top_n: int, hold_limit: int) -> set[str]:
    """신규는 top_n 이내, 이미 보유(또는 대상)인 종목은 hold_limit 이내면 유지."""
    held = set(held)
    return {r.code for r in ranked if r.rank <= top_n or (r.code in held and r.rank <= hold_limit)}
