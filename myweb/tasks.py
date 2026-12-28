import atexit
import fcntl
import logging
import os
import sys
import threading
import traceback
from datetime import datetime, date, timedelta

from apscheduler.schedulers.background import BackgroundScheduler
from django_apscheduler.jobstores import DjangoJobStore, register_events
from django.utils import timezone
from django.http import HttpRequest
from django.test.client import RequestFactory

# API 함수들을 분리된 모듈에서 임포트
from dolpha.api_data import (
    getAndSave_index_list,
    getAndSave_stock_description,
    getAndSave_stock_data,
    calculate_stock_analysis,
    getAndSave_index_data,
    getAndSave_shares_outstanding,
)
from dolpha.dart_parallel import run_parallel

SCHEDULER_LOG = os.environ.get("DOLPHA_SCHEDULER_LOG", "/tmp/scheduler.log")


def _slog(msg: str):
    """스케줄러 전용 로그 파일에 타임스탬프와 함께 기록 + stdout 출력"""
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(SCHEDULER_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

# 스케줄링할 작업 정의
# def my_scheduled_task():
#     print(f"Scheduled task executed at {timezone.now()}!")


def execute_api_task(api_function, api_name, endpoint_url):
    """
    공통 API 호출 로직을 처리하는 헬퍼 함수

    Args:
        api_function: 호출할 API 함수
        api_name: API 이름 (로깅용)
        endpoint_url: 엔드포인트 URL
    """
    _slog(f"[데이터수집] {api_name} 시작")
    try:
        request_factory = RequestFactory()
        request = request_factory.post(endpoint_url)
        response = api_function(request)

        if isinstance(response, tuple):
            status_code, data = response
            if status_code == 200 and data.get("status") == "OK":
                _slog(f"[데이터수집] {api_name} 완료")
            else:
                _slog(f"[데이터수집] {api_name} 실패: Status {status_code}, Data: {data}")
        elif hasattr(response, "status_code"):
            if response.status_code == 200:
                _slog(f"[데이터수집] {api_name} 완료")
            else:
                _slog(f"[데이터수집] {api_name} 실패: Status {response.status_code}")
        elif isinstance(response, dict) and response.get("status") == "OK":
            _slog(f"[데이터수집] {api_name} 완료")
        else:
            _slog(f"[데이터수집] {api_name} 완료 (응답: {response})")

    except Exception as e:
        _slog(f"[데이터수집] {api_name} 오류: {str(e)}")
        traceback.print_exc()


def my_cron_task_getAndSave_stock_description():
    execute_api_task(
        getAndSave_stock_description,
        "getAndSave_stock_description",
        "/getAndSave_stock_description",
    )


def my_cron_task_getAndSave_stock_data():
    execute_api_task(
        getAndSave_stock_data, "getAndSave_stock_data", "/getAndSave_stock_data"
    )


def my_cron_task_calculate_stock_analysis():
    execute_api_task(
        calculate_stock_analysis,
        "calculate_stock_analysis",
        "/calculate_stock_analysis",
    )
    # 분석 완료 후 MTT 캐시 무효화
    try:
        from dolpha.api_query import invalidate_mtt_cache
        invalidate_mtt_cache()
    except Exception:
        pass


def my_cron_task_getAndSave_stock_dartData():
    _slog("[데이터수집] DART 재무제표 수집 시작")
    try:
        result = run_parallel(workers=10)
        _slog(f"[데이터수집] DART 재무제표 수집 완료: {result['message']}")
    except Exception as e:
        _slog(f"[데이터수집] DART 재무제표 수집 오류: {e}")
        traceback.print_exc()


def my_cron_task_getAndSave_index_list():
    execute_api_task(
        getAndSave_index_list, "getAndSave_index_list", "/getAndSave_index_list"
    )


# ──────────────────────────────────────────────────────────────
# 자동매매 주기적 실행 (KIS_APP_KEY 환경변수가 있을 때만 활성화)
# ──────────────────────────────────────────────────────────────

def run_all_trading_cycles():
    """
    활성 TradingConfig가 있는 모든 유저의 트레이딩 사이클을 실행합니다.

    각 유저·전략이 사용할 KIS 계좌는 마이페이지에 등록한 사용자별 KisAccount를
    따른다 (dolpha.strategy_account). 계좌가 없는 전략은 TradingEngine이
    해당 종목만 건너뛰고 나머지는 계속 진행한다.
    """
    try:
        from myweb.models import TradingConfig
        from dolpha.trading_engine import TradingEngine

        users = (
            TradingConfig.objects
            .filter(is_active=True)
            .order_by("user")
            .values_list("user", flat=True)
            .distinct()
        )

        if not users:
            return

        _slog(f"[자동매매] 사이클 시작 (활성 유저 {len(users)}명)")
        from myweb.models import User
        for user_id in users:
            try:
                user = User.objects.get(pk=user_id)
                engine = TradingEngine(user=user)
                engine.run_trading_cycle()
                _slog(f"[자동매매] 유저 {user.email} 사이클 완료")
            except Exception as e:
                _slog(f"[자동매매] 유저 {user_id} 사이클 오류: {e}")
                traceback.print_exc()

    except Exception as e:
        _slog(f"[자동매매] run_all_trading_cycles 오류: {e}")
        traceback.print_exc()


def run_theme_surge_scan():
    """급등테마주: 토스증권 '지금 뜨는 산업'을 5분마다 수집·판정하고 후보를 등록한다.

    KIS 설정 여부와 무관하게 스캔·스냅샷 저장은 수행한다(타임라인은 조회 전용으로도 유용).
    실제 후보 등록은 theme_surge_enabled=True 인 유저에게만 일어난다.
    """
    from dolpha.trading_engine import TradingEngine

    # is_market_open()이 개장일(공휴일 포함)과 09:00~15:30을 모두 확인한다
    if not TradingEngine.is_market_open():
        return

    try:
        from dolpha.theme_surge import run_theme_scan

        result = run_theme_scan()
        if result.get("skipped"):
            return
        _slog(
            f"[급등테마] {result['slot']} 스캔 — 테마 {result['themes']}개,"
            f" 급등 {result['surges']}개, 후보 {result['candidates']}개,"
            f" 신규등록 {result['registered']}건"
        )
        for message in result.get("errors", []):
            _slog(f"[급등테마] 경고: {message}")
    except Exception as e:
        _slog(f"[급등테마] 스캔 오류: {e}")
        traceback.print_exc()


def cleanup_theme_surge_candidates():
    """급등테마주: 장 마감 후 끝내 진입하지 못한 후보 설정을 비활성화한다.

    설정 행과 1분봉은 남긴다 — 급등테마주 탭에서 날짜별로 되짚어 보고,
    사용자가 직접 삭제 버튼을 누를 때만 지운다.
    """
    try:
        from dolpha.theme_surge import cleanup_stale_candidates

        count = cleanup_stale_candidates()
        _slog(f"[급등테마] 미진입 후보 정리 완료: {count}건 비활성화")
    except Exception as e:
        _slog(f"[급등테마] 후보 정리 오류: {e}")
        traceback.print_exc()


def send_morning_health_check():
    """매일 아침 06시 서버 정상 작동 상태 보고 텔레그램 알림."""
    try:
        from dolpha.telegram_notifier import send_message_async
        from django.db import connection
        from django.utils import timezone
        import socket
        import platform

        # 1. DB 헬스체크
        connection.ensure_connection()
        db_status = "정상"

        # 2. 스케줄러 상태
        scheduler_status = "동작 중" if (_current_scheduler and _current_scheduler.running) else "확인 필요"

        # 3. 외부 API 상태 (토스·KIS·DART·FDR)
        from myweb.external_health import format_results, run_external_checks

        external_results = run_external_checks()
        has_external_failure = any(not r.is_ok for r in external_results)

        now_str = timezone.localtime(timezone.now()).strftime("%Y-%m-%d %H:%M:%S")
        host_name = socket.gethostname()

        headline = "🟠 [Dolpha 서버 상태 보고 — 외부 API 이상]" if has_external_failure else "🟢 [Dolpha 서버 상태 보고]"
        summary = (
            "외부 API 이상이 있습니다. 장 시작 전 확인이 필요합니다."
            if has_external_failure
            else "오늘 자동매매 및 급등테마 스케줄러가 정상 가동 준비 상태입니다."
        )
        message = (
            f"{headline}\n\n"
            f"📅 일시: {now_str}\n"
            f"🖥️ 호스트: {host_name} ({platform.system()})\n"
            f"⏱️ 스케줄러: {scheduler_status}\n"
            f"🗄️ 데이터베이스: {db_status}\n\n"
            f"🌐 외부 API\n{format_results(external_results)}\n\n"
            f"{summary}"
        )

        send_message_async(message)
        _slog("[모닝리포트] 06:00 서버 상태 텔레그램 전송 완료")
    except Exception as e:
        _slog(f"[모닝리포트] 서버 상태 보고 전송 실패: {e}")
        traceback.print_exc()


def my_cron_task_getAndSave_index_data():
    execute_api_task(
        getAndSave_index_data, "getAndSave_index_data", "/getAndSave_index_data"
    )


def build_snapshot_ledger_diff_report(user, snapshot_date, account) -> dict:
    """15:40 스냅샷 시점 계좌 실보유와 DB 장부 순보유의 diff 리포트를 생성합니다."""
    from collections import defaultdict
    from dolpha.kis.credentials import credential_for_account
    from dolpha.kis.trade import GetMyStockList
    from myweb.models import TradeEntry

    stocks = GetMyStockList(credential_for_account(account))
    account_qty_by_code = {
        s["StockCode"]: int(s.get("StockAmt", 0))
        for s in stocks
        if int(s.get("StockAmt", 0)) > 0
    }
    stock_names = {s["StockCode"]: s.get("StockName", "") for s in stocks}

    ledger_qty_by_code: dict[str, int] = defaultdict(int)
    entries = (
        TradeEntry.objects.filter(user=user, filled_quantity__gt=0)
        .exclude(entry_type="LEDGER_ADJUSTMENT")
        .values("stock_code", "stock_name", "trade_type", "filled_quantity")
    )
    for row in entries:
        code = row["stock_code"]
        stock_names.setdefault(code, row["stock_name"])
        qty = int(row["filled_quantity"] or 0)
        if row["trade_type"] == "BUY":
            ledger_qty_by_code[code] += qty
        elif row["trade_type"] == "SELL":
            ledger_qty_by_code[code] -= qty

    all_codes = sorted(set(account_qty_by_code) | set(ledger_qty_by_code))
    diffs = []
    for code in all_codes:
        acc_qty = account_qty_by_code.get(code, 0)
        led_qty = ledger_qty_by_code.get(code, 0)
        if acc_qty != led_qty:
            diffs.append({
                "stock_code": code,
                "stock_name": stock_names.get(code, ""),
                "account_qty": acc_qty,
                "ledger_qty": led_qty,
                "diff": acc_qty - led_qty,
            })

    return {
        "date": str(snapshot_date),
        "user_id": user.id,
        "account_name": account.name,
        "diffs": diffs,
    }


def save_daily_account_snapshots():
    """활성 TradingConfig가 있는 모든 유저의 기본 계좌 잔고 스냅샷을 저장합니다 (장 마감 후 호출)."""
    try:
        from datetime import date
        from dolpha.kis.auth import KisCredentialError
        from dolpha.kis.credentials import credential_for_account
        from dolpha.kis.trade import GetBalance
        from dolpha.strategy_account import get_default_account
        from myweb.models import User, DailyAccountSnapshot, TradingConfig

        user_ids = (
            TradingConfig.objects
            .filter(is_active=True)
            .values_list("user", flat=True)
            .distinct()
        )

        today = date.today()

        for user_id in user_ids:
            try:
                user = User.objects.get(pk=user_id)
                account = get_default_account(user)
                if account is None:
                    _slog(f"[계좌스냅샷] 유저 {user.email} — 등록된 KIS 계좌 없음, 건너뜀")
                    continue

                balance = GetBalance(credential_for_account(account))
                DailyAccountSnapshot.objects.update_or_create(
                    user=user,
                    date=today,
                    defaults={
                        "total_money": int(balance.get("TotalMoney", 0)),
                        "stock_money": int(balance.get("StockMoney", 0)),
                        "remain_money": int(balance.get("RemainMoney", 0)),
                        "stock_revenue": int(balance.get("StockRevenue", 0)),
                        "confirmed_capital": int(balance.get("ConfirmedCapital", 0)),
                    },
                )
                _slog(f"[계좌스냅샷] 유저 {user.email} {today} 저장 완료")
                try:
                    diff_report = build_snapshot_ledger_diff_report(user, today, account)
                    if diff_report["diffs"]:
                        _slog(f"[계좌스냅샷-장부Diff] {user.email} 차이 {len(diff_report['diffs'])}건: {diff_report['diffs']}")
                    else:
                        _slog(f"[계좌스냅샷-장부Diff] {user.email} 일치")
                except Exception as diff_err:
                    _slog(f"[계좌스냅샷-장부Diff] {user.email} 리포트 생성 실패: {diff_err}")
            except KisCredentialError as e:
                _slog(f"[계좌스냅샷] 유저 {user_id} 계좌 오류: {e}")
            except Exception as e:
                _slog(f"[계좌스냅샷] 유저 {user_id} 저장 오류: {e}")

    except Exception as e:
        _slog(f"[계좌스냅샷] save_daily_account_snapshots 오류: {e}")
        traceback.print_exc()


def my_cron_task_getAndSave_shares_outstanding():
    execute_api_task(
        getAndSave_shares_outstanding,
        "getAndSave_shares_outstanding",
        "/getAndSave_shares_outstanding",
    )


PIPELINE_STEPS = [
    my_cron_task_getAndSave_index_list,
    my_cron_task_getAndSave_stock_description,
    my_cron_task_getAndSave_index_data,
    my_cron_task_getAndSave_stock_data,
    my_cron_task_getAndSave_shares_outstanding,
    my_cron_task_calculate_stock_analysis,
    my_cron_task_getAndSave_stock_dartData,
]


def run_data_collection_pipeline(label: str = ""):
    """데이터 수집 파이프라인 - 각 단계가 완료된 후 다음 단계를 순차 실행"""
    tag = f"[파이프라인{':' + label if label else ''}]"
    _slog(f"{tag} 시작")
    for step in PIPELINE_STEPS:
        step()
    _slog(f"{tag} 완료")


def _start_sleep_watchdog(get_scheduler_fn, restart_fn):
    """
    macOS 슬립/웨이크 감지 워치독.
    time.sleep(30) 후 실제 경과 시간이 90초 이상이면 슬립에서 깨어난 것으로 판단하고
    스케줄러를 재시작한다.
    """
    import threading
    import time

    def _watchdog():
        while True:
            t0 = time.time()
            time.sleep(30)
            elapsed = time.time() - t0
            if elapsed > 90:  # 슬립에서 깨어난 경우
                _slog(f"[워치독] 슬립 감지 (경과 {elapsed:.0f}s) → 스케줄러 재시작")
                try:
                    scheduler = get_scheduler_fn()
                    if scheduler and scheduler.running:
                        # pause()로 트리거 계산 루프를 먼저 멈춰야 한다.
                        # shutdown()만 호출하면 이미 진행 중이던 트리거 계산 스레드가
                        # 종료 직후의 executor에 뒤늦게 작업을 제출하며
                        # "cannot schedule new futures after shutdown" 에러를 낸다.
                        scheduler.pause()
                        scheduler.shutdown(wait=True)
                except Exception as e:
                    _slog(f"[워치독] 기존 스케줄러 종료 실패: {e}")
                try:
                    # DB 커넥션 초기화 (슬립 후 stale 커넥션 방지)
                    from django.db import connections
                    for conn in connections.all():
                        conn.close_if_unusable_or_obsolete()
                    restart_fn()
                    _slog("[워치독] 스케줄러 재시작 완료")
                    run_catchup_pipeline_if_needed()
                except Exception as e:
                    _slog(f"[워치독] 스케줄러 재시작 실패: {e}")

    t = threading.Thread(target=_watchdog, daemon=True, name="scheduler-watchdog")
    t.start()


_current_scheduler = None
_scheduler_lock = threading.Lock()
_scheduler_lock_fd = None
_atexit_registered = False
_shutdown_handler_registered = False
_logger = logging.getLogger("myweb.scheduler")


def _get_lock_path() -> str:
    return os.environ.get("DOLPHA_SCHEDULER_LOCK_PATH", "/tmp/dolpha_scheduler.lock")


def acquire_scheduler_lock() -> bool:
    """두 프로세스에서 동시에 스케줄러가 뜨지 않도록 논블로킹 파일 락을 획득한다."""
    global _scheduler_lock_fd
    if _scheduler_lock_fd is not None:
        return True
    lock_path = _get_lock_path()
    fd = open(lock_path, "a+")
    try:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd.seek(0)
        fd.truncate()
        # 진단용: 락 보유 프로세스의 pid와 작업 폴더를 남긴다
        fd.write(f"{os.getpid()} {os.getcwd()}")
        fd.flush()
        _scheduler_lock_fd = fd
        return True
    except OSError:
        fd.close()
        return False


def release_scheduler_lock():
    """획득한 스케줄러 파일 락을 해제한다."""
    global _scheduler_lock_fd
    if _scheduler_lock_fd is None:
        return
    try:
        fcntl.flock(_scheduler_lock_fd.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        _scheduler_lock_fd.close()
    except OSError:
        pass
    _scheduler_lock_fd = None


def shutdown_scheduler():
    """프로세스 종료·리로드 시 스케줄러와 파일 락을 안전하게 정리한다."""
    global _current_scheduler
    scheduler = _current_scheduler
    _current_scheduler = None
    if scheduler is not None:
        try:
            if getattr(scheduler, "running", False):
                scheduler.shutdown(wait=False)
        except Exception as e:
            _logger.error("[스케줄러] 종료 중 오류(무시): %s", e)
    release_scheduler_lock()


class _ShutdownErrorLogHandler(logging.Handler):
    """APScheduler의 'cannot schedule new futures after shutdown' 감지 시 크래시 루프를 끊는다."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self._handling = False

    def emit(self, record):
        if self._handling:
            return
        msg = record.getMessage()
        exc_text = ""
        if record.exc_info and record.exc_info[1]:
            exc_text = str(record.exc_info[1])
        if "cannot schedule new futures after shutdown" in msg or "cannot schedule new futures after shutdown" in exc_text:
            self._handling = True
            try:
                _logger.error(
                    "[스케줄러] Executor 셧다운 상태 감지(리로드/종료). 크래시 루프 방지를 위해 스케줄러를 중지합니다."
                )
                shutdown_scheduler()
            finally:
                self._handling = False


def _ensure_shutdown_log_handler():
    global _shutdown_handler_registered
    if _shutdown_handler_registered:
        return
    ap_logger = logging.getLogger("apscheduler.scheduler")
    ap_logger.addHandler(_ShutdownErrorLogHandler())
    _shutdown_handler_registered = True


def get_scheduler_status() -> dict:
    """현재 스케줄러 실행 상태와 등록된 작업 목록(다음 실행 시각 포함)을 반환한다."""
    scheduler = _current_scheduler
    if scheduler is None or not getattr(scheduler, "running", False):
        return {"running": False, "jobs": []}
    jobs = []
    for job in scheduler.get_jobs():
        next_run = getattr(job, "next_run_time", None)
        jobs.append({
            "id": job.id,
            "next_run_time": next_run.isoformat() if next_run else None,
        })
    return {"running": True, "jobs": jobs}
_watchdog_started = False


def find_missing_date_range() -> tuple | None:
    """
    DB의 마지막 수집일과 어제 사이에 누락된 거래일 범위를 반환한다.
    누락이 없으면 None을 반환한다.

    Returns:
        (start_date_str, end_date_str) | None
    """
    try:
        from django.db.models import Max
        from myweb.models import StockOHLCV

        result = StockOHLCV.objects.aggregate(last=Max("date"))
        last_date = result["last"]

        if last_date is None:
            return None

        yesterday = date.today() - timedelta(days=1)

        if last_date >= yesterday:
            return None

        start = last_date + timedelta(days=1)
        end = yesterday

        # 범위 내 평일(월~금)이 하나도 없으면 실제 거래일 없음
        has_weekday = any(
            (start + timedelta(days=i)).weekday() < 5
            for i in range((end - start).days + 1)
        )
        if not has_weekday:
            return None

        return start.isoformat(), end.isoformat()

    except Exception as e:
        _slog(f"[캐치업] 누락 날짜 탐지 오류: {e}")
        return None


def run_catchup_pipeline_if_needed():
    """
    누락된 날짜 범위가 있으면 단일 파이프라인 실행으로 일괄 수집한다.
    별도 스레드에서 실행하여 스케줄러 시작을 블로킹하지 않는다.
    """
    missing = find_missing_date_range()
    if missing is None:
        return

    start_date, end_date = missing
    _slog(f"[캐치업] 누락 구간 감지: {start_date} ~ {end_date} → 파이프라인 1회 실행")

    import threading

    def _run():
        try:
            from django.test.client import RequestFactory
            from dolpha.api_data import run_daily_pipeline

            request = RequestFactory().post("/run_daily_pipeline")
            run_daily_pipeline(request, start_date=start_date, end_date=end_date)
            _slog(f"[캐치업] 완료: {start_date} ~ {end_date}")
        except Exception as e:
            _slog(f"[캐치업] 파이프라인 오류: {e}")
            traceback.print_exc()

    t = threading.Thread(target=_run, daemon=True, name="catchup-pipeline")
    t.start()


def collect_investor_flow_snapshots():
    """자동매매 대상 종목의 매매동향을 장마감 직전에 수집해 저장 (장 마감 후 조회용)"""
    from dolpha.investor_flow_collector import collect_and_save_investor_flow_snapshots

    _slog("[매매동향] 스냅샷 수집 시작")
    try:
        result = collect_and_save_investor_flow_snapshots()
        _slog(f"[매매동향] 스냅샷 수집 완료: {result}")
    except Exception as e:
        _slog(f"[매매동향] 스냅샷 수집 오류: {e}")
        traceback.print_exc()


def finalize_theme_exit_signals():
    """장 마감 후 아직 보유 중인 급등테마주 포지션을 '오버나이트'로 확정 기록 (타임라인용)."""
    from dolpha.theme_surge.exit_finalizer import finalize_theme_exit_signals as _finalize

    try:
        result = _finalize()
        _slog(f"[급등테마 청산확정] {result}")
    except Exception as e:
        _slog(f"[급등테마 청산확정] 오류: {e}")
        traceback.print_exc()


def _run_pipeline_1535():
    run_data_collection_pipeline("15시")


def _run_pipeline_2005():
    run_data_collection_pipeline("20시")


def start():
    global _current_scheduler, _watchdog_started, _atexit_registered
    with _scheduler_lock:
        if _current_scheduler is not None:
            if getattr(_current_scheduler, "running", False):
                _slog("[스케줄러] 이미 실행 중이므로 중복 시작을 건너뜁니다.")
                return _current_scheduler
            # 셧다운된 기존 스케줄러 인스턴스는 재사용하지 않고 폐기한다
            _current_scheduler = None

        if not acquire_scheduler_lock():
            _slog("[스케줄러] 다른 프로세스가 이미 스케줄러 락을 보유 중이므로 시작을 건너뜁니다.")
            return None

        _ensure_shutdown_log_handler()
        if not _atexit_registered:
            atexit.register(shutdown_scheduler)
            _atexit_registered = True

        scheduler = BackgroundScheduler(timezone="Asia/Seoul")  # 시간대 설정
    scheduler.add_jobstore(
        DjangoJobStore(), "default"
    )  # Django ORM을 작업 저장소로 사용

    def add_cron_job(func, hour, minute, job_id, description=""):
        """
        cron job 추가를 위한 헬퍼 함수

        Args:
            func: 실행할 함수
            hour: 실행 시간 (시)
            minute: 실행 시간 (분)
            job_id: 작업 고유 ID
            description: 작업 설명 (선택사항)
        """
        scheduler.add_job(
            func,
            trigger="cron",
            hour=hour,
            minute=minute,
            id=job_id,
            max_instances=1,
            replace_existing=True,
            misfire_grace_time=60,  # 잠깐의 재시작만 커버 — 슬립 누락은 캐치업 로직이 처리
        )
        print(f"Scheduled job '{job_id}' at {hour:02d}:{minute:02d} - {description}")

    # 파이프라인 1: 장 마감 후 (15:35 시작, 순차 실행)
    add_cron_job(
        _run_pipeline_1535,
        15, 35,
        "pipeline_1535",
        "데이터 수집 파이프라인 (장 마감 후)",
    )
    # 파이프라인 2: NXT마켓 반영 (20:05 시작, 순차 실행)
    add_cron_job(
        _run_pipeline_2005,
        20, 5,
        "pipeline_2005",
        "데이터 수집 파이프라인 (NXT마켓 반영)",
    )
    # 계좌 잔고 스냅샷 (15:40, KIS 설정 시에만 의미 있음)
    add_cron_job(
        save_daily_account_snapshots,
        15, 40,
        "save_daily_account_snapshots",
        "일별 계좌 잔고 스냅샷 저장",
    )

    # ── 상장주식수 주간 갱신 (월요일 08:00) ──────────────────────────
    scheduler.add_job(
        my_cron_task_getAndSave_shares_outstanding,
        trigger="cron",
        day_of_week="mon",
        hour=8,
        minute=0,
        id="shares_outstanding_weekly",
        max_instances=1,
        replace_existing=True,
    )
    print("Scheduled job 'shares_outstanding_weekly' at Monday 08:00 - 상장주식수 갱신 (약 8분)")

    # ── 매일 아침 06:00 서버 상태 헬스체크 보고 ────────────────────
    add_cron_job(
        send_morning_health_check,
        6, 0,
        "morning_health_check",
        "매일 아침 06:00 서버 정상 동작 보고 텔레그램 알림",
    )

    # ── 자동매매 사이클 ────────────────────────────────────────────
    # KIS 계좌는 이제 사용자별 DB(KisAccount)에서 관리되므로 서버 재시작 없이
    # 마이페이지에서 언제든 추가될 수 있다. 작업은 항상 등록하고, 활성
    # TradingConfig나 계좌가 없는 경우는 run_all_trading_cycles가 조용히 건너뛴다.
    scheduler.add_job(
        run_all_trading_cycles,
        trigger="cron",
        day_of_week="mon-fri",   # 평일만
        hour="9-15",             # 9시~15시 (is_market_open이 15:30 이후 차단)
        minute="*",              # 매 분
        second=7,                # 매분 07초 실행
        id="auto_trading_cycle",
        max_instances=1,         # 중복 실행 방지
        replace_existing=True,
        misfire_grace_time=30,   # 일시적 지연(1~30초)으로 인한 사이클 누락 방지
    )
    print("Scheduled job 'auto_trading_cycle' at every minute (09:00-15:59 Mon-Fri)")

    # ── 급등테마주 테마 스캔 (평일 09:00~15:30, 1분 주기) ───────────
    scheduler.add_job(
        run_theme_surge_scan,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*",              # 매 분 (is_market_open이 15:30 이후 차단)
        second=50,               # auto_trading_cycle(07초 시작, 평균 ~23초)과 겹침 방지
        id="theme_surge_scan",
        max_instances=1,
        replace_existing=True,
        misfire_grace_time=30,
    )
    print("Scheduled job 'theme_surge_scan' every minute (09:00-15:30 Mon-Fri)")

    # ── 급등테마주 미진입 후보 정리 (장 마감 후) ────────────────────
    add_cron_job(
        cleanup_theme_surge_candidates,
        15, 32,
        "theme_surge_cleanup",
        "급등테마주 미진입 후보 비활성화",
    )

    # ── 급등테마주 청산/오버나이트 확정 (장 마감 직후, 매매동향 스냅샷 15:29 이후) ──
    add_cron_job(
        finalize_theme_exit_signals,
        15, 31,
        "theme_surge_exit_finalize",
        "급등테마주 장 마감 시점 보유 포지션 오버나이트 확정",
    )

    # ── 매매동향 스냅샷 (KIS REAL 키 설정 시에만 등록, investor_flow API는 REAL 모드 고정) ──
    if os.environ.get("KIS_REAL_APP_KEY", ""):
        add_cron_job(
            collect_investor_flow_snapshots,
            15, 29,
            "collect_investor_flow_snapshots",
            "자동매매 대상 종목 매매동향 스냅샷 (장 마감 직전, 조회 가능한 마지막 시점)",
        )

    register_events(scheduler)  # Django 관리자 인터페이스와 통합
    scheduler.start()
    _current_scheduler = scheduler
    print("Scheduler started!", file=sys.stdout)

    status = get_scheduler_status()
    job_summary = ", ".join(
        f"{j['id']}({j['next_run_time']})" for j in status["jobs"]
    )
    _slog(f"[스케줄러] 시작 완료 (pid={os.getpid()}, jobs={len(status['jobs'])}): {job_summary}")

    run_catchup_pipeline_if_needed()  # 콜드 스타트 시 누락 데이터 보정

    if not _watchdog_started:
        _watchdog_started = True
        _start_sleep_watchdog(
            get_scheduler_fn=lambda: _current_scheduler,
            restart_fn=start,
        )
    return scheduler
