"""ETF 분류(레버리지·인버스·채권)와 중복 지수 묶음 키. 순수 함수."""

from __future__ import annotations

import re
from dataclasses import dataclass

# FDR StockListing("ETF/KR") Category
CATEGORY_DOMESTIC_INDEX = 1
CATEGORY_DOMESTIC_SECTOR = 2
CATEGORY_DERIVATIVE = 3
CATEGORY_OVERSEAS = 4
CATEGORY_COMMODITY = 5
CATEGORY_BOND = 6
CATEGORY_OTHER = 7

_LEVERAGE_RE = re.compile(r"레버리지|울트라|[2-3]\s*X", re.IGNORECASE)
_INVERSE_RE = re.compile(r"인버스|inverse|숏|short", re.IGNORECASE)
_BOND_RE = re.compile(
    r"채권|국채|국고채|회사채|통안|금리|머니마켓|단기자금|단기채|CD|KOFR|SOFR|크레딧|\bMMF\b",
    re.IGNORECASE,
)
_PAREN_RE = re.compile(r"\([^)]*\)")
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class EtfClass:
    is_leverage: bool
    is_inverse: bool
    is_bond: bool
    underlying_key: str


def underlying_key(name: str) -> str:
    """운용사 브랜드(첫 단어)와 괄호 표기((합성), (H) 등)를 지운 정규화 이름.

    같은 지수를 추종하는 여러 운용사 ETF를 한 묶음으로 보기 위한 근사 키다.
    """
    body = name.strip().split(" ", 1)
    rest = body[1] if len(body) > 1 else body[0]
    rest = _PAREN_RE.sub("", rest)
    return _SPACE_RE.sub("", rest).lower()


def classify(name: str, category: int | None) -> EtfClass:
    is_inverse = bool(_INVERSE_RE.search(name))
    is_leverage = bool(_LEVERAGE_RE.search(name))
    is_bond = category == CATEGORY_BOND or bool(_BOND_RE.search(name))
    return EtfClass(
        is_leverage=is_leverage,
        is_inverse=is_inverse,
        is_bond=is_bond,
        underlying_key=underlying_key(name),
    )
