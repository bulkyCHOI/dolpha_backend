"""ETF 마스터·메타·일봉 수집.

- 목록: FinanceDataReader StockListing("ETF/KR") — 코드·이름·Category·NAV
- 일봉: pykrx get_etf_ohlcv_by_date — OHLCV·거래대금·NAV (KRX 공개 데이터, KIS 호출 없음)

저장:
- Company(code, name, market="ETF")
- EtfMeta(분류 플래그, 20일 평균 거래대금·괴리율)
- StockOHLCV(주식과 같은 테이블, change는 전일 종가 대비 비율)

fetch_* 함수는 DB를 건드리지 않는다. save_* 함수만 DB에 쓴다.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional, Sequence

from myweb.markets import ETF_MARKET

from .classify import classify

logger = logging.getLogger(__name__)

STATS_WINDOW = 20
DEFAULT_SLEEP_SEC = 0.3  # KRX 과호출 방지


@dataclass(frozen=True)
class EtfListing:
    code: str
    name: str
    category: Optional[int]
    nav: Optional[float]


@dataclass(frozen=True)
class EtfBar:
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    trading_value: float
    nav: Optional[float]


@dataclass(frozen=True)
class EtfStats:
    avg_trading_value: Optional[float]
    avg_premium_pct: Optional[float]


# ── 조회 (DB 무관) ──────────────────────────────────────────────

def fetch_etf_listing() -> list[EtfListing]:
    import FinanceDataReader as fdr

    df = fdr.StockListing("ETF/KR")
    return [
        EtfListing(
            code=str(row.Symbol).zfill(6),
            name=str(row.Name),
            category=_int_or_none(row.Category),
            nav=_float_or_none(row.NAV),
        )
        for row in df.itertuples(index=False)
    ]


def fetch_etf_bars(code: str, start: date, end: date) -> list[EtfBar]:
    from pykrx import stock

    df = stock.get_etf_ohlcv_by_date(start.strftime("%Y%m%d"), end.strftime("%Y%m%d"), code)
    if df is None or df.empty:
        return []
    bars = []
    for ts, row in df.iterrows():
        close = float(row["종가"])
        if close <= 0:
            continue
        bars.append(EtfBar(
            date=ts.date(),
            open=float(row["시가"]) or close,
            high=float(row["고가"]) or close,
            low=float(row["저가"]) or close,
            close=close,
            volume=float(row["거래량"]),
            trading_value=float(row["거래대금"]),
            nav=_float_or_none(row.get("NAV")),
        ))
    return bars


def compute_stats(bars: Sequence[EtfBar], window: int = STATS_WINDOW) -> EtfStats:
    recent = list(bars)[-window:]
    if not recent:
        return EtfStats(None, None)
    avg_value = sum(b.trading_value for b in recent) / len(recent)
    premiums = [abs(b.close / b.nav - 1) * 100 for b in recent if b.nav]
    avg_premium = sum(premiums) / len(premiums) if premiums else None
    return EtfStats(avg_value, avg_premium)


def change_rates(bars: Sequence[EtfBar], prev_close: Optional[float]) -> list[float]:
    rates = []
    for bar in bars:
        rates.append(bar.close / prev_close - 1 if prev_close else 0.0)
        prev_close = bar.close
    return rates


# ── 저장 ───────────────────────────────────────────────────────

def save_etf_master(listings: Iterable[EtfListing]) -> dict:
    """Company(market=ETF)·EtfMeta 분류를 upsert. 주식 코드와 겹치면 건너뛴다."""
    from django.db import transaction

    from myweb.models import Company, EtfMeta

    listings = list(listings)
    existing = dict(
        Company.objects.filter(code__in=[x.code for x in listings]).values_list("code", "market")
    )
    created = updated = skipped = 0
    with transaction.atomic():
        for item in listings:
            market = existing.get(item.code)
            if market is not None and market != ETF_MARKET:
                logger.warning("ETF 코드 %s가 %s 종목과 겹쳐 건너뜀", item.code, market)
                skipped += 1
                continue
            company, was_created = Company.objects.update_or_create(
                code=item.code, defaults={"name": item.name, "market": ETF_MARKET}
            )
            cls = classify(item.name, item.category)
            EtfMeta.objects.update_or_create(
                code=company,
                defaults={
                    "category": item.category,
                    "underlying_key": cls.underlying_key,
                    "is_leverage": cls.is_leverage,
                    "is_inverse": cls.is_inverse,
                    "is_bond": cls.is_bond,
                    "nav": item.nav,
                },
            )
            created += was_created
            updated += not was_created
    return {"created": created, "updated": updated, "skipped": skipped}


def save_etf_bars(code: str, bars: Sequence[EtfBar]) -> int:
    """해당 날짜 일봉을 교체 저장하고 EtfMeta 20일 통계를 갱신한다."""
    from django.db import transaction

    from myweb.models import EtfMeta, StockOHLCV

    if not bars:
        return 0
    prev = (
        StockOHLCV.objects.filter(code_id=code, date__lt=bars[0].date)
        .order_by("-date").values_list("close", flat=True).first()
    )
    rows = [
        StockOHLCV(
            code_id=code, date=b.date, open=b.open, high=b.high, low=b.low,
            close=b.close, volume=b.volume, change=rate,
        )
        for b, rate in zip(bars, change_rates(bars, prev))
    ]
    stats = compute_stats(bars)
    with transaction.atomic():
        StockOHLCV.objects.filter(code_id=code, date__in=[b.date for b in bars]).delete()
        StockOHLCV.objects.bulk_create(rows, batch_size=1000)
        EtfMeta.objects.filter(code_id=code).update(
            avg_trading_value_20d=stats.avg_trading_value,
            avg_premium_pct_20d=stats.avg_premium_pct,
        )
    return len(rows)


def collect_etfs(
    start: date,
    end: date,
    codes: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    sleep_sec: float = DEFAULT_SLEEP_SEC,
    log=print,
) -> dict:
    """목록 갱신 후 ETF별 일봉 수집. dry_run이면 DB를 전혀 건드리지 않는다."""
    listings = fetch_etf_listing()
    if codes:
        wanted = set(codes)
        listings = [x for x in listings if x.code in wanted]
    log(f"ETF 목록 {len(listings)}개 ({start} ~ {end}){' [dry-run]' if dry_run else ''}")

    master = {"created": 0, "updated": 0, "skipped": 0} if dry_run else save_etf_master(listings)
    saved_bars = failed = 0
    for i, item in enumerate(listings, start=1):
        try:
            bars = fetch_etf_bars(item.code, start, end)
            saved_bars += len(bars) if dry_run else save_etf_bars(item.code, bars)
        except Exception as exc:  # 한 종목 실패가 전체를 막지 않게
            failed += 1
            logger.exception("ETF %s 일봉 수집 실패", item.code)
            log(f"  실패 {item.code} {item.name}: {exc}")
        if i % 100 == 0:
            log(f"  진행 {i}/{len(listings)}")
        time.sleep(sleep_sec)
    return {"etfs": len(listings), **master, "bars": saved_bars, "failed": failed}


def _int_or_none(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None  # NaN 제외
