"""시장국면 필터 (A안): 전일 종가 기준 KOSPI/KOSDAQ 20일 이동평균 비교."""

from __future__ import annotations

from datetime import date
import logging

from django.utils import timezone

logger = logging.getLogger(__name__)

KOSPI_CODE = "0001"
KOSDAQ_CODE = "1001"
DEFAULT_MA_PERIOD = 20


def _index_below_ma(index_code: str, reference_date: date, ma_period: int) -> tuple[bool | None, float | None, float | None]:
    """전일 종가가 ma_period일 이동평균 아래인지 반환한다. 데이터 부족 시 (None, None, None)."""
    from myweb.models import IndexOHLCV

    closes = list(
        IndexOHLCV.objects.filter(code_id=index_code, date__lt=reference_date)
        .order_by("-date")
        .values_list("close", flat=True)[:ma_period]
    )
    if len(closes) < ma_period:
        return None, None, None

    prev_close = float(closes[0])
    ma_value = sum(float(c) for c in closes) / ma_period
    return prev_close < ma_value, prev_close, ma_value


def is_market_bearish(
    reference_date: date | None = None,
    ma_period: int = DEFAULT_MA_PERIOD,
) -> tuple[bool, dict]:
    """전일 종가 기준 KOSPI와 KOSDAQ이 모두 20일 이동평균 아래이면 True를 반환한다."""
    ref_date = reference_date or timezone.localdate()

    kospi_below, kospi_close, kospi_ma = _index_below_ma(KOSPI_CODE, ref_date, ma_period)
    kosdaq_below, kosdaq_close, kosdaq_ma = _index_below_ma(KOSDAQ_CODE, ref_date, ma_period)

    detail = {
        "reference_date": ref_date.isoformat(),
        "ma_period": ma_period,
        "kospi_close": kospi_close,
        "kospi_ma": kospi_ma,
        "kospi_below": kospi_below,
        "kosdaq_close": kosdaq_close,
        "kosdaq_ma": kosdaq_ma,
        "kosdaq_below": kosdaq_below,
    }

    if kospi_below is None or kosdaq_below is None:
        logger.debug("시장국면 필터: 지수 OHLCV 데이터 부족 (%s)", detail)
        return False, detail

    bearish = bool(kospi_below and kosdaq_below)
    return bearish, detail
