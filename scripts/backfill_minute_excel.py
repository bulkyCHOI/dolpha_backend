"""KIS 주식일별분봉조회(FHKST03010230) 기반 백테스트용 1분봉 엑셀 수집기.

원칙:
- 운영 DB 쓰기 금지 (SELECT만 수행).
- 실계좌 데이터 키('REAL') 사용, 초당 2건 이하(0.55초 간격) 보수적 호출.
- EGW00215 수신 시 즉시 대기 및 속도 하향.
- 중단 후 재개 가능 (이미 수집된 날짜/종목 시트는 건너뜀).
- 저장: /Users/jaesungchoi/Project/Dolpha/backtest_data/minute/YYYY-MM-DD.xlsx (종목코드별 시트)
- 매니페스트: /Users/jaesungchoi/Project/Dolpha/backtest_data/minute/_manifest.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import django
import openpyxl
import pytz
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "dolpha.settings")
django.setup()

import dolpha.kis.auth as kis_auth  # noqa: E402
from dolpha.kis.auth import GetHeaders, get_url_base  # noqa: E402
from myweb.models import StockMinuteOhlcv, ThemeLeaderCandidate  # noqa: E402

_PROD_TOKEN_PATH = "/Users/jaesungchoi/Project/Dolpha/backend/kis_token_real_c7ddd802f0b8.json"
if os.path.exists(_PROD_TOKEN_PATH):
    with open(_PROD_TOKEN_PATH, "r", encoding="utf-8") as _tf:
        _PROD_TOK = json.load(_tf).get("access_token", "")
    if _PROD_TOK:
        kis_auth.get_access_token = lambda account="REAL": _PROD_TOK
        kis_auth._get_token = lambda cred: _PROD_TOK

KST = pytz.timezone("Asia/Seoul")
OUT_DIR = Path("/Users/jaesungchoi/Project/Dolpha/backtest_data/minute")
MANIFEST_PATH = OUT_DIR / "_manifest.csv"

_PATH = "uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice"
_TR_ID = "FHKST03010230"


def fetch_daily_minute_bars(stock_code: str, target_date: dt.date, sleep_sec: float) -> tuple[list[dict], str, float]:
    """KIS 주식일별분봉조회로 특정 일자의 09:00~15:30 1분봉을 역방향 페이징 조회."""
    url = f"{get_url_base('REAL')}/{_PATH}"
    headers = GetHeaders(tr_id=_TR_ID, mode="REAL")
    date_str = target_date.strftime("%Y%m%d")

    all_rows: dict[str, dict] = {}
    current_end = "153000"
    cur_sleep = sleep_sec

    for _ in range(15):  # 30건 * 15 = 450분 (09:00~15:30 = 390분 충분히 커버)
        params = {
            "FID_COND_MRKT_DIV_CODE": "J",
            "FID_INPUT_ISCD": stock_code,
            "FID_INPUT_HOUR_1": current_end,
            "FID_INPUT_DATE_1": date_str,
            "FID_PW_DATA_INCU_YN": "N",
            "FID_FAKE_TICK_INCU_YN": "",
        }
        time.sleep(cur_sleep)
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=10, verify=False)
            data = resp.json()
        except Exception as e:
            return [], f"ERR:{e}", cur_sleep

        msg_cd = data.get("msg_cd", "")
        if msg_cd == "EGW00215":
            print(f"   [WARN] EGW00215 rate limit hit! 15초 대기 후 속도 하향...")
            time.sleep(15.0)
            cur_sleep = max(cur_sleep, 1.0)
            continue

        if data.get("rt_cd") != "0":
            return [], f"API_ERR:{msg_cd}:{data.get('msg1', '')}", cur_sleep

        output2 = data.get("output2") or []
        if not output2:
            break

        min_hhmmss = None
        for row in output2:
            r_date = row.get("stck_bsop_date", "")
            r_time = row.get("stck_cntg_hour", "")
            if r_date != date_str or not r_time:
                continue
            if "090000" <= r_time <= "153000":
                dt_str = f"{target_date.isoformat()} {r_time[:2]}:{r_time[2:4]}:00"
                all_rows[r_time] = {
                    "datetime": dt_str,
                    "open": float(row.get("stck_oprc") or 0),
                    "high": float(row.get("stck_hgpr") or 0),
                    "low": float(row.get("stck_lwpr") or 0),
                    "close": float(row.get("stck_prpr") or 0),
                    "volume": float(row.get("cntg_vol") or 0),
                }
            if min_hhmmss is None or r_time < min_hhmmss:
                min_hhmmss = r_time

        if not min_hhmmss or min_hhmmss <= "090000" or min_hhmmss >= current_end:
            break
        # 다음 페이지는 min_hhmmss 직전 분으로
        t_obj = dt.datetime.strptime(min_hhmmss, "%H%M%S") - dt.timedelta(minutes=1)
        current_end = t_obj.strftime("%H%M%S")

    sorted_bars = [all_rows[k] for k in sorted(all_rows.keys())]
    status = "OK" if sorted_bars else "EMPTY"
    return sorted_bars, status, cur_sleep


def main():
    now_kst = dt.datetime.now(KST)
    if now_kst.hour < 17 and "--force" not in sys.argv:
        print(f"현재 시각 {now_kst.strftime('%H:%M')} KST — 17:00 이후 실행 원칙에 따라 종료합니다.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 대상 세트 조회 (분봉 없는 것 우선)
    cand_sets = set(
        ThemeLeaderCandidate.objects.filter(date__gte=dt.date(2026, 8, 18))
        .values_list("date", "stock_code")
        .distinct()
    )
    existing_db = set(
        (r["bar_datetime"].astimezone(KST).date(), r["stock_code"])
        for r in StockMinuteOhlcv.objects.filter(
            bar_datetime__gte=dt.datetime(2026, 8, 18, 0, 0, tzinfo=pytz.UTC)
        ).values("bar_datetime", "stock_code").distinct()
    )

    missing_first = sorted([k for k in cand_sets if k not in existing_db], reverse=True)
    print(f"전체 후보 세트: {len(cand_sets)}개 | DB 미보유(우선 수집): {len(missing_first)}개")

    # 매니페스트 초기화/로드
    done_keys = set()
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["status"] in ("OK", "EMPTY"):
                    done_keys.add((dt.date.fromisoformat(row["date"]), row["stock_code"]))
    else:
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["date", "stock_code", "status", "bars_count", "message"])

    # 날짜별로 그룹핑
    by_date: dict[dt.date, list[str]] = defaultdict(list)
    for d, code in missing_first:
        if (d, code) not in done_keys:
            by_date[d].append(code)

    sleep_sec = 0.55
    total_todo = sum(len(v) for v in by_date.values())
    print(f"신규 수집 대상: {total_todo}개 (이미 완료 {len(done_keys)}개 건너뜀)")

    processed = 0
    for d in sorted(by_date.keys(), reverse=True):
        xlsx_path = OUT_DIR / f"{d.isoformat()}.xlsx"
        if xlsx_path.exists():
            wb = openpyxl.load_workbook(xlsx_path)
        else:
            wb = openpyxl.Workbook()
            # 기본 시트 제거용 플래그
            if "Sheet" in wb.sheetnames and len(wb.sheetnames) == 1:
                wb["Sheet"].title = "_init_"

        for code in by_date[d]:
            if code in wb.sheetnames:
                continue
            bars, status, sleep_sec = fetch_daily_minute_bars(code, d, sleep_sec)
            if bars:
                ws = wb.create_sheet(title=code)
                ws.append(["datetime", "open", "high", "low", "close", "volume"])
                for b in bars:
                    ws.append([b["datetime"], b["open"], b["high"], b["low"], b["close"], b["volume"]])
            if "_init_" in wb.sheetnames and len(wb.sheetnames) > 1:
                del wb["_init_"]

            with open(MANIFEST_PATH, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([d.isoformat(), code, status, len(bars), ""])

            processed += 1
            if processed % 20 == 0:
                print(f"   진행: {processed}/{total_todo} ({d} {code}: {status}, {len(bars)}봉)")
                wb.save(xlsx_path)

        if len(wb.sheetnames) > 0 and "_init_" not in wb.sheetnames:
            wb.save(xlsx_path)


if __name__ == "__main__":
    main()
