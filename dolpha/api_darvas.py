"""다바스 채널 API.

엔드포인트:
  GET /darvas/top    — 코스피 시가총액 상위 N 종목 + 현재 채널 상태
  GET /darvas/chart  — 종목 일봉 + 기울어진 평행 채널(상승/횡보/하락 분류)
"""

import logging

from django.http import JsonResponse
from ninja import Router

from myweb.models import Company, StockAnalysis, StockOHLCV

from .darvas import detect_channels
from .darvas.channel_detector import STATUS_ACTIVE
from .darvas.config import CHART_DAYS_DEFAULT, TOP_N_DEFAULT, WARMUP_BARS

logger = logging.getLogger(__name__)

darvas_router = Router()

MAX_TOP_N = 50
MAX_CHART_DAYS = 1000
OHLCV_FIELDS = ("date", "open", "high", "low", "close", "volume")


def _error(status: int, message: str) -> JsonResponse:
    return JsonResponse({"status": "ERROR", "message": message}, status=status)


def _load_ohlcv(code: str, limit: int) -> list:
    rows = (
        StockOHLCV.objects.filter(code_id=code, open__gt=0)
        .order_by("-date")
        .values(*OHLCV_FIELDS)[:limit]
    )
    return list(reversed(list(rows)))


def _channels_for(bars: list) -> list:
    return detect_channels(
        [b["high"] for b in bars],
        [b["low"] for b in bars],
        [b["close"] for b in bars],
    )


def _channel_to_dict(channel, bars: list) -> dict:
    fit = channel.fit
    start_idx, end_idx = channel.start_idx, channel.end_idx
    return {
        "start": bars[start_idx]["date"].isoformat(),
        "end": bars[end_idx]["date"].isoformat(),
        "upper_start": round(fit.upper_at(start_idx), 2),
        "upper_end": round(fit.upper_at(end_idx), 2),
        "lower_start": round(fit.lower_at(start_idx), 2),
        "lower_end": round(fit.lower_at(end_idx), 2),
        "trend": channel.trend,
        "status": channel.status,
        "slope_pct": round(fit.slope_pct_at(channel.confirm_idx), 1),
        "width_pct": round(fit.width_pct_at(end_idx), 1),
    }


def _position_in_channel(close: float, channel, idx: int) -> float:
    """idx 봉 기준 채널 안에서 현재가 위치를 0(하단)~100(상단) %로 환산."""
    lower = channel.fit.lower_at(idx)
    span = channel.fit.upper_at(idx) - lower
    return round((close - lower) / span * 100, 1) if span else 0.0


@darvas_router.get("/top")
def darvas_top(request, n: int = TOP_N_DEFAULT):
    n = max(1, min(n, MAX_TOP_N))
    try:
        latest = StockAnalysis.objects.latest("date").date
        rows = list(
            StockAnalysis.objects.filter(
                date=latest, code__market="KOSPI", market_cap__isnull=False
            )
            .order_by("-market_cap")
            .values("code_id", "code__name", "market_cap")[:n]
        )
    except StockAnalysis.DoesNotExist:
        return _error(404, "분석 데이터가 없습니다")
    except Exception:
        logger.exception("darvas top 조회 실패")
        return _error(500, "시가총액 상위 종목 조회에 실패했습니다")

    items = []
    for rank, row in enumerate(rows, start=1):
        bars = _load_ohlcv(row["code_id"], WARMUP_BARS * 2)
        channels = _channels_for(bars) if bars else []
        last_channel = channels[-1] if channels else None
        close = bars[-1]["close"] if bars else None
        items.append({
            "rank": rank,
            "code": row["code_id"],
            "name": row["code__name"],
            "market_cap": row["market_cap"],
            "close": close,
            "channel": _channel_to_dict(last_channel, bars) if last_channel else None,
            "position_pct": (
                _position_in_channel(close, last_channel, len(bars) - 1)
                if last_channel and last_channel.status == STATUS_ACTIVE else None
            ),
        })
    return JsonResponse({"status": "OK", "date": latest.isoformat(), "data": items})


@darvas_router.get("/chart")
def darvas_chart(request, code: str, days: int = CHART_DAYS_DEFAULT):
    if not code.isalnum() or len(code) > 12:
        return _error(400, "잘못된 종목코드입니다")
    days = max(30, min(days, MAX_CHART_DAYS))
    company = Company.objects.filter(code=code).values("code", "name").first()
    if not company:
        return _error(404, "종목을 찾을 수 없습니다")
    try:
        bars = _load_ohlcv(code, days + WARMUP_BARS)
        channels = _channels_for(bars)
    except Exception:
        logger.exception("darvas chart 계산 실패 code=%s", code)
        return _error(500, "차트 데이터 계산에 실패했습니다")

    visible_from = max(0, len(bars) - days)
    visible_channels = [c for c in channels if c.end_idx >= visible_from]
    ohlcv = [
        {**b, "date": b["date"].isoformat(), "volume": int(b["volume"])}
        for b in bars[visible_from:]
    ]
    return JsonResponse({
        "status": "OK",
        "code": company["code"],
        "name": company["name"],
        "ohlcv": ohlcv,
        "channels": [_channel_to_dict(c, bars) for c in visible_channels],
    })
