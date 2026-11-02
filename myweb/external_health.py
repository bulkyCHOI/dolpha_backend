"""외부 API 헬스체크 — 매일 06시 서버 상태 보고에 포함된다.

각 점검은 실제 운영 경로와 같은 함수/엔드포인트를 1회 호출해,
계약 변경(예: 토스 deviceId 쿠키 요구)이나 인증 만료를 장 시작 전에 드러낸다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable

import requests

DART_COMPANY_URL = "https://opendart.fss.or.kr/api/company.json"
DART_PROBE_CORP_CODE = "00126380"  # 삼성전자
REQUEST_TIMEOUT_SEC = 10


@dataclass(frozen=True)
class CheckResult:
    name: str
    is_ok: bool
    detail: str
    elapsed_ms: int


def _check_toss() -> str:
    from dolpha.theme_surge.toss_client import fetch_theme_ranking, fetch_theme_stocks

    ranks = fetch_theme_ranking(limit=5)
    if not ranks:
        raise RuntimeError("테마 랭킹 0건")
    stocks = fetch_theme_stocks(ranks[0].tics_id, max_pages=1)
    if not stocks:
        raise RuntimeError(f"'{ranks[0].name}' 구성종목 0건")
    return f"랭킹 {len(ranks)}건, 구성종목 {len(stocks)}건"


def _check_kis() -> str:
    from dolpha.kis.holiday import _fetch_holidays, _today_kst

    days = _fetch_holidays(_today_kst())
    if not days:
        raise RuntimeError("휴장일 응답 0건")
    return f"휴장일 조회 {len(days)}일치 (토큰·시세 API 정상)"


def _check_dart() -> str:
    from dolpha.dart_parallel import DART_API_KEY

    res = requests.get(
        DART_COMPANY_URL,
        params={"crtfc_key": DART_API_KEY, "corp_code": DART_PROBE_CORP_CODE},
        timeout=REQUEST_TIMEOUT_SEC,
    )
    res.raise_for_status()
    body = res.json()
    if body.get("status") != "000":
        raise RuntimeError(f"status={body.get('status')} {body.get('message', '')}")
    return "기업개황 조회 정상"


def _check_fdr() -> str:
    import FinanceDataReader as fdr

    from dolpha.kis.holiday import _today_kst

    df = fdr.DataReader("005930", _today_kst() - timedelta(days=10))
    if df is None or df.empty:
        raise RuntimeError("시세 0건")
    return f"최근 시세 {len(df)}건"


CHECKS: tuple[tuple[str, Callable[[], str]], ...] = (
    ("토스 테마(TICS)", _check_toss),
    ("KIS", _check_kis),
    ("DART", _check_dart),
    ("FinanceDataReader", _check_fdr),
)


def _run_one(name: str, check: Callable[[], str]) -> CheckResult:
    started = time.monotonic()
    try:
        detail = check()
        is_ok = True
    except Exception as e:  # 점검 하나의 실패가 보고 전체를 막지 않도록
        detail = f"{type(e).__name__}: {str(e)[:150]}"
        is_ok = False
    elapsed_ms = int((time.monotonic() - started) * 1000)
    return CheckResult(name, is_ok, detail, elapsed_ms)


def run_external_checks() -> list[CheckResult]:
    return [_run_one(name, check) for name, check in CHECKS]


def format_results(results: list[CheckResult]) -> str:
    lines = [
        f"{'✅' if r.is_ok else '❌'} {r.name}: {r.detail} ({r.elapsed_ms}ms)"
        for r in results
    ]
    return "\n".join(lines)
