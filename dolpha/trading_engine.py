"""
Django 통합 자동매매 엔진

autobot/tradingBot/autoTrading_Bot.py 를 Django 환경으로 포팅.

주요 변경 사항:
  - 파일 기반 trade_history.json  →  TradeEntry DB
  - 파일 기반 trading_configs.json →  TradingConfig DB
  - CSV 거래 로그                   →  TradeEntry DB (status/entry_type 필드)
  - CSV 거래 요약                   →  TradingSummary DB
  - KIS Common 모듈                →  dolpha.kis.trade
  - limit 기반 GetOhlcv             →  날짜 범위 기반 stockCommon.GetOhlcv

사용법 (APScheduler cron job 등에서):
    from dolpha.trading_engine import TradingEngine
    engine = TradingEngine(user=some_user)
    engine.run_trading_cycle()
"""

import time
import traceback
from typing import TYPE_CHECKING
from datetime import date as date_cls, datetime, timedelta
from dataclasses import replace
from decimal import Decimal
from typing import NamedTuple

from django.db import transaction
from django.db.models import Sum, Max
from django.utils import timezone as tz

from myweb.models import TradingConfig, TradeEntry, TradingSummary, StockMinuteOhlcv
from dolpha.kis import trade as KIS
from dolpha.kis.auth import KisCredential, KisCredentialError
from dolpha.kis.credentials import credential_for_account
from dolpha.order_log import order_log
from dolpha.stockCommon import GetOhlcv, GetNowDateStr
from dolpha.strategy_account import get_active_accounts, resolve_account
from dolpha import telegram_notifier
from dolpha.theme_surge.config import DEFAULT_MAX_POSITION_PCT

# 주문 접수 후 실제 체결을 확인할 때의 재시도 횟수·간격.
# 접수 직후에는 체결 조회에 아직 잡히지 않는 경우가 있어 몇 번 더 본다.
# 강제청산 시각(여러 포지션이 동시에 시장가로 몰리는 구간)엔 호가 소진에 3초보다
# 오래 걸려 부분체결로 오판·방치되는 사례가 있었다 — 재시도 폭을 넉넉히 둔다.
FILL_CONFIRM_RETRIES = 8
FILL_CONFIRM_INTERVAL_SEC = 2.0

if TYPE_CHECKING:
    from dolpha.theme_surge.exit_rules import ExitSettings

# 미체결·부분체결 대응
MAX_SELL_RETRY = 3                 # SELL 미달 시 재주문 최대 횟수
SELL_RETRY_INTERVAL_SEC = 1.0      # SELL 재주문 간 대기 시간
SELL_RETRY_BUDGET_SEC = 20.0       # 재주문 루프 전체 시간 상한 (매분 사이클을 막지 않도록)
CANCEL_CONFIRM_RETRIES = 3         # 취소 접수 후 반영 확인 조회 횟수
CANCEL_CONFIRM_INTERVAL_SEC = 1.0

# 분봉 백필 정책
BACKFILL_STALE_MINUTES = 3        # 마지막 분봉이 이 시간보다 낡으면 백필을 다시 시도
MAX_BACKFILLS_PER_CYCLE = 2       # 한 사이클에서 허용할 풀 백필 횟수 (KIS 호출량·사이클 지연 상한)


class NetPosition(NamedTuple):
    """한 전략(TradingConfig)의 장부상 순보유."""

    qty: int          # BUY FILLED - SELL FILLED
    avg_price: float   # 총 매수 기준 가중평균 (0.0 = 보유 없음)


def _pop_order_error(side: str) -> str:
    """직전 KIS 주문 실패 사유를 꺼내고 비운다.

    남겨두면 다음 주문이 실패했을 때 이전 사유를 잘못 기록하게 되므로 즉시 소비한다.
    """
    return KIS.LAST_ORDER_ERROR.pop(side, "")


import threading

_SNAPSHOT_ALERT_LOCK = threading.Lock()
_SNAPSHOT_ALERT_COUNTS: dict[tuple[str, str], int] = {}
_SNAPSHOT_ALERT_THRESHOLD = 3


def _record_snapshot_failure(account_key: str, kind: str, msg: str) -> None:
    """계좌·종류별 연속 실패 횟수를 기록하고, 임계치(3회) 도달 시 1회 알림을 발송합니다."""
    with _SNAPSHOT_ALERT_LOCK:
        state_key = (account_key, kind)
        count = _SNAPSHOT_ALERT_COUNTS.get(state_key, 0) + 1
        _SNAPSHOT_ALERT_COUNTS[state_key] = count
    if count == _SNAPSHOT_ALERT_THRESHOLD:
        telegram_notifier.notify_alert_async(kind, msg)


def _record_snapshot_recovery(account_key: str, kind: str, account_name: str) -> None:
    """조회 성공 시 실패 카운터를 초기화하고, 알림이 발송됐던 상태면 회복 알림을 1회 보냅니다."""
    with _SNAPSHOT_ALERT_LOCK:
        prev = _SNAPSHOT_ALERT_COUNTS.pop((account_key, kind), 0)
    if prev >= _SNAPSHOT_ALERT_THRESHOLD:
        telegram_notifier.notify_alert_async(
            f"{kind} 회복",
            f"계좌 '{account_name}' {kind} 상태가 정상 회복되었습니다.",
        )


class TradingEngine:
    """
    사용자 1명의 TradingConfig(is_active=True) 목록을 순회하며
    매매 사이클을 실행합니다.
    """

    # 분봉 백필 이력은 클래스 레벨로 공유한다.
    # 사이클마다 엔진 인스턴스가 새로 만들어지므로 인스턴스 속성으로 두면
    # 매 분 전 종목 풀 백필이 반복되어 사이클이 수 분씩 길어지고,
    # max_instances=1 스케줄러가 나머지 분을 통째로 스킵한다.
    _backfill_done_date: str = ""
    _backfilled_at: dict[str, datetime] = {}
    _post_close_backfill_date: str = ""
    # 오버나이트 관련 캐시는 모두 KST 날짜 기준으로 하루 한 번만 계산한다.
    #  _overnight_decision: (config.id, KST date) → 이월 여부 (매 사이클 재평가·중복 조회 방지)
    #  _days_held_cache:    (config.id, KST date) → 보유 거래일 수 (달력 루프·휴장일 조회 반복 방지)
    _overnight_cache_date: str = ""
    _overnight_decision: dict[int, bool] = {}
    _days_held_cache: dict[int, int] = {}
    # 일일 고점 동기화 날짜 (보유 종목의 OHLCV 고점과 DB peak_price 대조 보정)
    _peak_sync_date: str = ""

    def __init__(self, user):
        """
        Args:
            user: myweb.models.User 인스턴스
        """
        self.user = user
        self.trading_configs: list[TradingConfig] = []
        # 급등테마주 진입 판정 시그널 (매수 성공 시 executed 표시용)
        self._last_theme_signal = None
        # 직전 매도 실패 에러 메시지
        self.last_sell_error: str = ""
        # 전략 → 자격증명 캐시. 사이클 중 계좌 조회·복호화를 반복하지 않는다.
        self._credential_cache: dict[str, KisCredential] = {}
        self._load_configs()

    # ──────────────────────────────────────────────
    # 설정 로드
    # ──────────────────────────────────────────────

    def _load_configs(self):
        """활성화된 TradingConfig 목록을 DB에서 로드합니다."""
        self.trading_configs = list(
            TradingConfig.objects.filter(user=self.user, is_active=True)
        )
        print(
            f"[TradingEngine] 활성 설정 {len(self.trading_configs)}개 로드됨"
            f" (유저: {self.user.username})"
        )

    # ──────────────────────────────────────────────
    # 전략별 거래 계좌
    # ──────────────────────────────────────────────

    def _credential_for(self, config: TradingConfig) -> KisCredential:
        """해당 설정의 전략에 지정된 계좌 자격증명을 반환합니다.

        Raises:
            KisCredentialError: 지정 계좌도 기본 계좌도 없는 경우
        """
        strategy_type = config.strategy_type
        cached = self._credential_cache.get(strategy_type)
        if cached is not None:
            return cached

        credential = credential_for_account(resolve_account(self.user, strategy_type))
        self._credential_cache[strategy_type] = credential
        return credential

    # ──────────────────────────────────────────────
    # DB 기반 매수 이력 조회
    # ──────────────────────────────────────────────

    def _buy_entries(self, config: TradingConfig):
        """이 전략(config)의 BUY/FILLED TradeEntry 쿼리셋 반환.

        종목코드가 아니라 trading_config 로 필터한다 — 같은 종목이 여러 전략에
        동시에 편입돼 있어도 각 전략의 장부는 완전히 분리된다.
        """
        return TradeEntry.objects.filter(
            user=self.user,
            trading_config=config,
            trade_type="BUY",
            status="FILLED",
        ).order_by("filled_at")

    def _config_net_position(self, config: TradingConfig) -> "NetPosition":
        """이 전략의 장부상 순보유 수량과 평단가를 반환합니다.

        계좌 잔고(GetMyStockList)는 같은 종목을 보유한 모든 전략의 수량이 합산돼
        오므로, 전략별 청산·분할익절은 반드시 이 장부 기준 수량으로 실행해야 한다.

        net_qty 는 부분매도를 차감한 잔량, avg_price 는 총 매수 기준 가중평균이다
        (평균원가법상 잔량의 단가와 같으므로 부분매도를 차감하지 않는다).

        Returns:
            NetPosition(qty, avg_price). 보유가 없으면 NetPosition(0, 0.0).
        """
        buys = list(self._buy_entries(config))
        if not buys:
            return NetPosition(0, 0.0)

        buy_qty = sum(e.filled_quantity for e in buys)
        # 청산 시 BUY는 CANCELLED로 바뀌지만 SELL은 FILLED로 남는다.
        # 현재 사이클의 첫 매수 이후 매도만 차감해야 과거 사이클 매도가 섞이지 않는다.
        # 재주문 매도 등에서 filled_at이 누락된(None) 경우 created_at 기준으로 보완한다.
        from django.db.models import Q
        sold_qty = (
            TradeEntry.objects.filter(
                user=self.user,
                trading_config=config,
                trade_type="SELL",
                status="FILLED",
            )
            .filter(
                Q(filled_at__gte=buys[0].filled_at)
                | Q(filled_at__isnull=True, created_at__gte=buys[0].created_at)
            )
            .aggregate(total=Sum("filled_quantity"))["total"]
            or 0
        )
        net_qty = max(0, buy_qty - sold_qty)

        total_amount = sum(float(e.filled_price) * e.filled_quantity for e in buys)
        avg_price = total_amount / buy_qty if buy_qty > 0 else 0.0
        return NetPosition(net_qty, avg_price)

    def _invalidate_cycle_holdings(self, config: TradingConfig) -> None:
        """매도 주문/체결 후 해당 계좌의 사이클 보유종목 캐시를 무효화한다."""
        cycle_holdings = getattr(self, "_cycle_holdings", None)
        if not cycle_holdings:
            return
        try:
            account_key = self._credential_for(config).token_cache_key
            cycle_holdings.pop(account_key, None)
        except Exception:  # noqa: BLE001
            pass

    def _is_sell_retry_blocked(self, config: TradingConfig, max_backoff_minutes: int = 30) -> bool:
        """연속 매도 FAILED가 3회 이상이면 상한 있는 지수 백오프 동안만 대기한다(영구 차단 금지)."""
        recent_sells = list(
            TradeEntry.objects.filter(
                user=self.user, trading_config=config, trade_type="SELL"
            ).order_by("-created_at")[:10]
        )
        consecutive_fails = 0
        for e in recent_sells:
            if e.status == "FAILED":
                consecutive_fails += 1
            else:
                break
        if consecutive_fails < 3 or not recent_sells:
            return False
        backoff_minutes = min(max_backoff_minutes, 2 ** (consecutive_fails - 2))
        last_fail_at = recent_sells[0].ordered_at or recent_sells[0].created_at
        if last_fail_at and (tz.now() - last_fail_at) < timedelta(minutes=backoff_minutes):
            return True
        return False

    def _deactivate_config(self, config: TradingConfig) -> bool:
        """
        포지션 전량 청산 시 TradingConfig의 모든 포지션 추적 상태를 초기화합니다.
        - BUY/FILLED 엔트리 → CANCELLED
        - trailing_stop_peak_price → None
        - staged_exit_completed_stages → []
        - is_active → False

        비활성화 전에 실제 계좌에 해당 종목이 남아있지 않음을 확인합니다.

        Returns:
            비활성화 성공 여부 (False = 계좌에 잔량이 있어 비활성화 거부)
        """
        stock_code = config.stock_code
        stock_name = config.stock_name

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 매도 주문 차단")
            self.last_sell_error = "일일 손실한도 도달로 전체 매매가 중지되었습니다."
            return False

        if self._is_kill_switch_active():
            print(f"[{stock_name}] 전역 킬스위치 활성화 — 신규 매수 주문 차단")
            return False

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 신규 매수 주문 차단")
            return False

        # 계좌 실제 보유 수량 확인 — 다른 전략 몫과 구분해서 확인해야 함
        try:
            cred = self._credential_for(config)
            account_key = cred.token_cache_key
            my_stocks = getattr(self, "_cycle_holdings", {}).get(account_key)
            if my_stocks is None:
                my_stocks = KIS.GetMyStockList(cred)
            account_qty = self._get_account_qty_for_strategy(config, my_stocks)
            if account_qty > 0:
                order_log(
                    f"[비활성화거부] {stock_name}({stock_code}) — 계좌에 {account_qty}주"
                    f" 실보유 중입니다. 수동 매도 또는 다음 사이클에서 재시도하세요."
                )
                return False
        except Exception as e:  # noqa: BLE001
            order_log(
                f"[비활성화경고] {stock_name}({stock_code}) 계좌 조회 실패: {e}"
                f" — 수동 확인 필요"
            )
            # 조회 실패해도 계속 진행 (롤백하지 않음)

        self._buy_entries(config).update(status="CANCELLED")
        config.trailing_stop_peak_price = None
        config.staged_exit_completed_stages = []
        # 급등테마주 청산 좌표도 함께 초기화 — 다음 진입은 그때의 눌림 저점으로 다시 잡는다
        config.theme_pullback_low = None
        config.theme_t_value = None
        config.theme_trailing_started = False
        config.is_active = False
        config.save(update_fields=[
            "trailing_stop_peak_price",
            "staged_exit_completed_stages",
            "theme_pullback_low",
            "theme_t_value",
            "theme_trailing_started",
            "is_active",
        ])
        # 분봉은 남긴다 — 진입 판정 차트가 지난 날짜의 근거 데이터로 사용한다.
        # 재등록 시 누락 구간만 백필하면 되므로 백필 이력만 초기화한다.
        self._backfilled_at.pop(stock_code, None)
        print(f"[{stock_name}] 포지션 청산 완료 — 자동매매 비활성화")
        return True

    def get_entry_count(self, config: TradingConfig) -> int:
        """이 전략의 현재 보유 매수 횟수 (BUY/FILLED 체결 건수)."""
        return self._buy_entries(config).count()

    def get_last_entry_price(self, config: TradingConfig) -> float | None:
        """이 전략의 마지막 매수 체결가."""
        entry = self._buy_entries(config).last()
        return float(entry.filled_price) if entry else None

    def get_average_price(self, config: TradingConfig) -> float | None:
        """이 전략의 가중 평균 매수가 (없으면 None)."""
        pos = self._config_net_position(config)
        return pos.avg_price if pos.avg_price > 0 else None

    def _get_account_qty_for_strategy(
        self, config: TradingConfig, my_stocks: list[dict]
    ) -> int:
        """
        이 전략이 청산할 수 있는 실제 계좌 수량을 계산합니다.

        같은 종목을 여러 활성 전략이 보유하면 계좌 잔고는 합산되므로,
        이 전략의 청산 수량 = 계좌 실보유 - (다른 활성 전략의 장부 순보유)

        Returns:
            이 전략이 청산할 수 있는 수량 (0 이상)
        """
        # 계좌 실보유
        account_qty = self._extract_holding_info(config.stock_code, my_stocks)["qty"]
        if account_qty <= 0:
            return 0

        # 다른 활성 전략의 장부 수량 합산
        # 계좌가 다른 전략은 잔고가 합산되지 않으므로 같은 계좌의 전략만 차감한다.
        my_account_key = self._credential_for(config).token_cache_key
        other_strategies_qty = 0
        for other_config in TradingConfig.objects.filter(
            user=self.user,
            is_active=True,
            stock_code=config.stock_code,
        ).exclude(id=config.id):
            try:
                if self._credential_for(other_config).token_cache_key != my_account_key:
                    continue
            except KisCredentialError:
                continue
            pos = self._config_net_position(other_config)
            other_strategies_qty += pos.qty

        # 이 전략의 청산 가능 수량
        available_qty = max(0, account_qty - other_strategies_qty)
        return available_qty

    # ──────────────────────────────────────────────
    # ATR 계산
    # ──────────────────────────────────────────────

    def get_atr(self, stock_code: str, period: int = 14) -> float | None:
        """
        DB에 사전 계산된 20일 ATR(StockAnalysis.atr)을 조회합니다.
        period 파라미터는 하위 호환을 위해 유지하나 DB 값 사용으로 무시됩니다.
        """
        try:
            from myweb.models import StockAnalysis, Company
            company = Company.objects.filter(code=stock_code).first()
            if not company:
                print(f"[{stock_code}] ATR 조회: Company 없음")
                return None
            analysis = StockAnalysis.objects.filter(code=company).order_by("-date").first()
            if not analysis or analysis.atr <= 0:
                print(f"[{stock_code}] ATR 조회: StockAnalysis 없음 또는 ATR=0")
                return None
            return float(analysis.atr)
        except Exception as e:
            print(f"[{stock_code}] ATR 조회 오류: {e}")
            return None

    # ──────────────────────────────────────────────
    # 포지션 크기 계산
    # ──────────────────────────────────────────────

    def calculate_position_size(self, config: TradingConfig, balance: dict, current_price: float = 0.0) -> float:
        """매매모드별 포지션 크기(원)를 구한 뒤 전략별 비중 상한을 적용합니다."""
        pos_amount = self._raw_position_size(config, balance, current_price)
        try:
            confirmed_capital = float(balance["ConfirmedCapital"])
        except (KeyError, TypeError, ValueError):
            return pos_amount
        return self._cap_position_amount(config, pos_amount, confirmed_capital)

    def _position_cap_pct(self, config: TradingConfig) -> float | None:
        """이 설정에 적용할 1종목 최대 비중(%).

        theme_surge 뿐만 아니라 모든 전략(htf, mtt, fifty_day_high, weekly_high 등)에
        계좌 대비 기본 최대 20.0% 상한을 적용합니다.
        (TradingDefaults나 theme_exit_settings에 설정된 값이 있으면 우선 반영하되 기본 20.0%)
        """
        if config.strategy_type == "theme_surge":
            cap = self._theme_exit_settings().max_position_pct
            return cap if cap and cap > 0 else DEFAULT_MAX_POSITION_PCT

        # 일반 전략 (htf, mtt, fifty_day_high, weekly_high 등)
        try:
            defaults = getattr(self.user, "trading_defaults", None)
            if defaults is not None:
                cap = getattr(defaults, "theme_surge_max_position_pct", None)
                if cap and cap > 0:
                    return float(cap)
        except Exception:
            pass

        return DEFAULT_MAX_POSITION_PCT

    def _order_amount_cap_pct(self, config: TradingConfig) -> float | None:
        """1회 주문금액 상한(%).

        TradingDefaults.max_order_amount_pct가 설정되어 있으면 그 값을 사용하고,
        미설정 시 실계좌(REAL)는 기본 5.0%, 모의계좌(VIRTUAL)는 None(미적용)을 반환한다.
        """
        try:
            defaults = getattr(self.user, "trading_defaults", None)
            configured = getattr(defaults, "max_order_amount_pct", None)
            if configured is not None and float(configured) > 0:
                return float(configured)
        except Exception:
            pass

        try:
            cred = self._credential_for(config)
            if not cred.is_virtual:
                return 5.0
        except Exception:
            pass
        return None

    def _is_kill_switch_active(self) -> bool:
        """전역 킬스위치(settings.TRADING_KILL_SWITCH 또는 TradingDefaults.global_kill_switch) 확인."""
        from django.conf import settings

        if getattr(settings, "TRADING_KILL_SWITCH", False):
            return True
        try:
            defaults = getattr(self.user, "trading_defaults", None)
            return bool(getattr(defaults, "global_kill_switch", False))
        except Exception:
            return False

    def _is_daily_loss_halt_active(self) -> bool:
        """일일 손실한도 도달 시 전체 매매 중지 옵션이 켜져 있고 한도에 도달했는지 확인."""
        try:
            from myweb.models import TradingDefaults
            defaults = TradingDefaults.objects.filter(user=self.user).first()
            if not getattr(defaults, "halt_all_trading_on_daily_loss", False):
                return False
            from dolpha.theme_surge.entry_gates import load_entry_gate_settings
            gate_settings = load_entry_gate_settings(defaults)
            from django.utils import timezone
            from dolpha.theme_surge.entry_context import load_daily_stats
            stats = load_daily_stats(self.user, timezone.now())
            if gate_settings.daily_max_losses and stats.realized_losses >= gate_settings.daily_max_losses:
                return True
            if gate_settings.daily_max_loss_pct:
                balances = getattr(self, "_cycle_balances", None) or {}
                total_cap = sum(
                    float(b.get("ConfirmedCapital") or 0)
                    for b in balances.values()
                    if isinstance(b, dict)
                )
                if total_cap > 0:
                    loss_pct = -stats.realized_pnl / total_cap * 100.0
                    if loss_pct >= gate_settings.daily_max_loss_pct:
                        return True
        except Exception:
            pass
        return False

    def _cap_position_amount(
        self, config: TradingConfig, pos_amount: float, confirmed_capital: float
    ) -> float:
        """1종목 비중이 상한을 넘지 않도록 포지션 금액을 잘라냅니다.

        급등테마주는 손절가가 눌림 저점이라 손절폭이 1~2%로 얕게 잡히는 경우가 많고,
        "계좌 손실 X% ÷ 손절폭" 공식이 그대로면 한 종목에 계좌의 절반 이상이 실린다.
        손절이 체결되는 한 손실은 X%로 유지되지만, 갭·거래정지처럼 손절이 밀리는
        상황에서는 단일 종목 리스크가 그대로 계좌 리스크가 되므로 비중 자체를 막는다.
        (동시 추적 후보가 여러 개일 때 첫 종목이 현금을 다 소진하는 것도 함께 방지된다.)
        """
        if pos_amount <= 0 or confirmed_capital <= 0:
            return pos_amount

        cap_pct = self._position_cap_pct(config)
        order_cap_pct = self._order_amount_cap_pct(config)
        if order_cap_pct is not None:
            cap_pct = min(cap_pct, order_cap_pct) if cap_pct is not None else order_cap_pct
        if cap_pct is None:
            return pos_amount

        cap_amount = confirmed_capital * cap_pct / 100.0
        if pos_amount <= cap_amount:
            return pos_amount

        print(
            f"[{config.stock_name}] 비중 상한 적용:"
            f" 산출={pos_amount:,.0f}원({pos_amount / confirmed_capital * 100:.1f}%)"
            f" → 상한={cap_amount:,.0f}원({cap_pct:.1f}%)"
        )
        return cap_amount

    def _raw_position_size(self, config: TradingConfig, balance: dict, current_price: float = 0.0) -> float:
        """
        매매모드에 따른 총 포지션 크기(원)를 계산합니다.
          - manual : 확정원금 × max_loss% ÷ stop_loss%
          - atr    : (확정원금 × max_loss%) ÷ (ATR × stop_loss배수 / 현재가)
        기준: ConfirmedCapital(예수금+보유주식 매수원가 합계, 계좌 총자산)을 사용.
        이 값은 매수 체결 후에도 거의 줄지 않으므로(현금이 주식으로 전환될 뿐),
        실제 가용현금(RemainMoney) 부족 여부는 이 함수가 아니라 호출부와
        execute_buy_order()에서 별도로 검증한다.
        비중 상한은 호출부인 calculate_position_size()가 적용한다.
        """
        try:
            confirmed_capital = float(balance["ConfirmedCapital"])
            mode              = config.trading_mode
            max_loss_pct      = (config.max_loss or 2.0) / 100.0  # 기본 2%

            if mode == "manual":
                stop_pct   = (config.stop_loss or 8.0) / 100.0
                pos_amount = confirmed_capital * max_loss_pct / stop_pct
                print(
                    f"[{config.stock_name}] Manual 포지션:"
                    f" 확정원금={confirmed_capital:,.0f}, 위험={max_loss_pct*100:.1f}%,"
                    f" 손절={stop_pct*100:.1f}%, 포지션={pos_amount:,.0f}원"
                )
                return pos_amount

            elif mode in ("atr", "turtle"):
                atr = self.get_atr(config.stock_code)
                if atr:
                    if not current_price:
                        current_price = float(KIS.GetCurrentPrice(config.stock_code, self._credential_for(config)))
                    if not current_price or current_price <= 0:
                        print(f"[{config.stock_name}] 현재가 조회 실패 — 포지션 계산 불가")
                        return 0.0
                    stop_multiplier = config.stop_loss or 2.0
                    risk_amount     = confirmed_capital * max_loss_pct
                    stop_loss_price = atr * stop_multiplier
                    stop_loss_ratio = stop_loss_price / current_price
                    pos_amount      = risk_amount / stop_loss_ratio
                    print(
                        f"[{config.stock_name}] ATR 포지션:"
                        f" 확정원금={confirmed_capital:,.0f}, ATR={atr:.1f}원,"
                        f" 손절폭={stop_loss_price:,.0f}원({stop_loss_ratio*100:.1f}%),"
                        f" 포지션={pos_amount:,.0f}원"
                    )
                    return pos_amount
                else:
                    # ATR 실패 → manual 방식으로 fallback (8% 고정 손절 사용)
                    # config.stop_loss는 ATR 배수이므로 퍼센트로 사용하면 단위 오류 발생
                    print(f"[{config.stock_name}] ATR 실패 → Manual fallback")
                    stop_pct   = 0.08
                    pos_amount = confirmed_capital * max_loss_pct / stop_pct
                    return pos_amount

            else:
                # 알 수 없는 모드 → manual 방식
                stop_pct   = (config.stop_loss or 8.0) / 100.0
                pos_amount = confirmed_capital * max_loss_pct / stop_pct
                return pos_amount

        except Exception as e:
            print(f"[{config.stock_name}] 포지션 크기 계산 오류: {e}")
            return 0.0

    # ──────────────────────────────────────────────
    # 피라미딩 금액 계산
    # ──────────────────────────────────────────────

    def calculate_pyramiding_amounts(
        self, config: TradingConfig, total_amount: float
    ) -> list[float]:
        """
        피라미딩 각 차수별 증분 금액 배열을 반환합니다.
        config.positions 에 비율 배열이 있으면 그것을 사용하고,
        없으면 균등 분할합니다.
        """
        pyramid_count = config.pyramiding_count or 0
        total_entries = pyramid_count + 1  # 최초 진입 포함

        positions = config.positions or []
        if not positions:
            # 균등 분할
            return [total_amount / total_entries] * total_entries

        # positions 배열의 앞 total_entries 항목 합계로 정규화
        slice_ = positions[:total_entries]
        total_ratio = sum(slice_) or 1
        return [total_amount * r / total_ratio for r in slice_]

    def get_current_entry_amount(
        self, config: TradingConfig, total_amount: float
    ) -> float:
        """현재 진입 차수에 해당하는 증분 금액을 반환합니다."""
        current_count = self.get_entry_count(config)
        amounts = self.calculate_pyramiding_amounts(config, total_amount)
        print(
            f"[{config.stock_name}] 진입 차수={current_count}, 금액 배열={amounts}"
        )
        if current_count < len(amounts):
            return amounts[current_count]
        return 0.0  # 피라미딩 한도 초과

    # ──────────────────────────────────────────────
    # 진입 조건 체크
    # ──────────────────────────────────────────────

    def check_entry_conditions(
        self,
        config: TradingConfig,
        current_price: float,
        holding_info: dict,
    ) -> bool:
        """
        신규 진입 또는 피라미딩 조건을 체크합니다.
        이미 보유 중이면 피라미딩 조건을 확인합니다.
        """
        try:
            holding_qty = holding_info["qty"]

            if holding_qty > 0:
                print(
                    f"[{config.stock_name}] 보유 중({holding_qty}주)"
                    f" → 피라미딩 조건 체크"
                )
                return self.check_pyramiding_conditions(
                    config, current_price, holding_qty
                )

            # 급등테마주: 가격 트리거 대신 1분봉 눌림목·돌파·외국인 수급으로 판정
            if config.strategy_type == "theme_surge":
                return self.check_theme_surge_entry(config, current_price)

            # 신규 진입: entry_point 이상이면 진입
            entry_point = config.entry_point or 0
            print(
                f"[{config.stock_name}] 신규 진입 체크:"
                f" 현재가={current_price:,.0f}, 진입가={entry_point:,.0f}"
            )
            if entry_point > 0 and current_price >= entry_point:
                print(f"[{config.stock_name}] 신규 진입 조건 충족")
                return True
            print(f"[{config.stock_name}] 신규 진입 조건 불충족")
            return False

        except Exception as e:
            print(f"[{config.stock_name}] 진입 조건 체크 오류: {e}")
            return False

    # ──────────────────────────────────────────────
    # 급등테마주 진입 판정
    # ──────────────────────────────────────────────

    def check_theme_surge_entry(
        self, config: TradingConfig, current_price: float
    ) -> bool:
        """
        급등테마주 전략의 신규 진입 조건을 판정하고 판정 이력을 저장합니다.

        조건: 1분봉 눌림목 → 전고점 돌파 → 외국인 매수세 (3단 모두 충족).
        청산/익절은 기존 Manual 설정을 그대로 사용하므로 여기서 다루지 않습니다.
        """
        from dolpha.theme_surge import check_theme_surge_entry as _check
        from dolpha.theme_surge.entry_gates import block_reason

        try:
            use_foreign = self._theme_surge_uses_foreign_filter()
            decision = _check(
                stock_code=config.stock_code,
                current_price=current_price,
                use_foreign_filter=use_foreign,
                prev_foreign_net_buy=self._last_foreign_net_buy(config.stock_code),
            )

            # 전고점이 20봉 이상 유지되므로 돌파 상태도 여러 분 지속된다.
            # 그대로 두면 같은 전고점에 매 사이클 진입 신호가 떠 피라미딩 한도까지
            # 연속 매수되므로, 이미 진입한 전고점은 한 번만 인정한다.
            if decision.passed and self._already_entered_on(config, decision.prev_high):
                decision = replace(
                    decision,
                    passed=False,
                    reason=f"이미 진입한 전고점 ({decision.prev_high:,.0f}) — 중복 진입 방지",
                )

            # 패턴 신호가 떠도 리스크 게이트(마감 시각·서킷브레이커)·품질 필터에 걸리면
            # 진입하지 않는다. 막힌 신호도 passed 판정 전 사유와 함께 남겨 사후 검증에 쓴다.
            context = self._theme_entry_context(config, current_price, decision)
            if decision.passed and context["block_reason"]:
                decision = replace(
                    decision,
                    passed=False,
                    reason=block_reason(context["block_reason"], decision.reason),
                )

            from django.conf import settings as django_settings
            if decision.passed and getattr(django_settings, "THEME_SURGE_MARKET_REGIME_FILTER", True):
                from dolpha.theme_surge.market_regime import is_market_bearish

                bearish, regime_detail = is_market_bearish()
                if bearish:
                    msg = (
                        f"시장국면 필터 차단(약세장): "
                        f"KOSPI {regime_detail['kospi_close']:.2f}<MA20({regime_detail['kospi_ma']:.2f}), "
                        f"KOSDAQ {regime_detail['kosdaq_close']:.2f}<MA20({regime_detail['kosdaq_ma']:.2f})"
                    )
                    print(f"[{config.stock_name}] {msg}")
                    decision = replace(
                        decision,
                        passed=False,
                        reason=f"{msg} | 신호: {decision.reason}",
                    )

            print(
                f"[{config.stock_name}] 급등테마주 진입 판정:"
                f" {'충족' if decision.passed else '미충족'} — {decision.reason}"
            )
            self._save_theme_entry_signal(config, current_price, decision, context)
            if decision.passed:
                self._apply_theme_exit_levels(config, current_price, decision)
            return decision.passed

        except Exception as e:
            print(f"[{config.stock_name}] 급등테마주 진입 판정 오류: {e}")
            return False

    def _theme_exit_settings(self):
        """유저의 급등테마주 청산 설정을 읽습니다 (없으면 config.py 기본값)."""
        from dolpha.kis.auth import KisCredentialError
        from dolpha.strategy_account import resolve_account
        from dolpha.theme_surge.exit_rules import load_exit_settings

        account_mode = None
        try:
            acct = resolve_account(self.user, "theme_surge")
            account_mode = getattr(acct, "account_mode", None) or getattr(acct, "mode", None)
        except KisCredentialError:
            pass
        return load_exit_settings(
            getattr(self.user, "trading_defaults", None),
            account_mode=account_mode,
        )

    def _uses_theme_exit(self, config: TradingConfig) -> bool:
        """이 설정에 급등테마주 전용 청산 규칙을 적용해야 하는지 판정합니다."""
        if config.strategy_type != "theme_surge":
            return False
        return self._theme_exit_settings().use_own_exit

    def _theme_entry_stage_allowed(self, config: TradingConfig, now=None) -> bool:
        """분할 진입 차단 규칙을 확인합니다.

        당일 청산 전략이므로 다음 중 하나라도 참이면 추가 진입을 차단합니다:
        1. 분할 익절이 이미 시작됨 — 익절된 포지션의 비중을 되돌려 총 리스크를 증가시킴
        2. 트레일링 추적 시작됨 — 청산 관리 국면에서 재매수는 변동성 확대 위험
        3. 강제청산 임박 (10분 버퍼) — 직전 진입이 강제청산에 곧바로 걸려 왕복 비용만 남음

        Args:
            config: TradingConfig 인스턴스
            now: 기준 시각 (기본: django.utils.timezone.localtime())

        Returns:
            bool: True면 진입 가능, False면 차단
        """
        from dolpha.theme_surge.config import ENTRY_STAGE_CUTOFF_BUFFER_MIN

        settings = self._theme_exit_settings()

        # 1. 분할 익절이 이미 시작됨
        if config.staged_exit_completed_stages:
            return False

        # 2. 트레일링 추적 시작됨
        if config.theme_trailing_started:
            return False

        # 3. 강제청산 임박
        if settings.force_exit_enabled:
            if now is None:
                now = tz.localtime()
            # 오늘의 force_exit 시간을 계산한다
            force_exit_dt = tz.make_aware(
                datetime.combine(now.date(), settings.force_exit_time),
                tz.get_current_timezone()
            )
            cutoff_dt = force_exit_dt - timedelta(minutes=ENTRY_STAGE_CUTOFF_BUFFER_MIN)
            # 현재가 오늘의 cutoff 이후인지 확인 (오늘 cutoff 도달 또는 내일 이후)
            if now >= cutoff_dt:
                return False

        return True

    def _apply_theme_exit_levels(
        self, config: TradingConfig, entry_price: float, decision
    ) -> None:
        """진입 신호에서 손절가(눌림 저점)와 1T 폭을 뽑아 설정에 확정 저장합니다.

        포지션 사이즈는 이 손절폭을 기준으로 계산되므로, 매수 주문보다 먼저
        저장되어야 합니다 (호출 순서: 진입 판정 → 여기 → 포지션 계산 → 매수).
        """
        from dolpha.theme_surge.exit_rules import derive_entry_levels, stop_loss_pct

        settings = self._theme_exit_settings()
        if not settings.use_own_exit:
            return

        levels = derive_entry_levels(
            pullback_low=decision.pullback_low,
            breakout_price=entry_price,
            entry_price=entry_price,
        )
        if levels is None:
            print(f"[{config.stock_name}] 청산 좌표 계산 실패 — 기존 설정값 유지")
            return

        stop_price, t_value = levels
        stop_pct = stop_loss_pct(entry_price, stop_price)
        if stop_pct is None:
            print(f"[{config.stock_name}] 손절폭 산출 실패 — 기존 설정값 유지")
            return

        # 이미 보유 중(피라미딩)이면 최초 진입 시 확정한 좌표를 그대로 유지한다
        if config.theme_pullback_low:
            return

        config.theme_pullback_low = stop_price
        config.theme_t_value = t_value
        config.theme_trailing_started = False
        config.staged_exit_completed_stages = []
        config.stop_loss = stop_pct
        config.max_loss = settings.max_loss_pct
        config.save(update_fields=[
            "theme_pullback_low",
            "theme_t_value",
            "theme_trailing_started",
            "staged_exit_completed_stages",
            "stop_loss",
            "max_loss",
        ])
        print(
            f"[{config.stock_name}] 청산 좌표 확정:"
            f" 손절={stop_price:,.0f}({stop_pct:.2f}%), 1T={t_value:,.0f}원,"
            f" 계좌리스크={settings.max_loss_pct:.2f}%"
        )

    def _theme_surge_uses_foreign_filter(self) -> bool:
        """유저 설정에서 외국인 매수세 필터 사용 여부를 읽습니다 (기본 True)."""
        try:
            return bool(self.user.trading_defaults.theme_surge_use_foreign_filter)
        except Exception:
            return True

    def _last_foreign_net_buy(self, stock_code: str) -> int | None:
        """직전 판정 시 기록된 외국인 순매수(주). 없으면 None."""
        from myweb.models import ThemeEntrySignal

        row = (
            ThemeEntrySignal.objects.filter(
                user=self.user, stock_code=stock_code, foreign_net_buy__isnull=False
            )
            .order_by("-checked_at")
            .values_list("foreign_net_buy", flat=True)
            .first()
        )
        return row

    def _already_entered_on(self, config: TradingConfig, prev_high: float | None) -> bool:
        """오늘 이 전고점으로 이미 매수를 체결했는지 확인합니다.

        판정 기준은 실제 체결(executed=True) 입니다. 주문이 거부된 경우는
        진입하지 못한 것이므로 같은 전고점에서 다시 시도할 수 있어야 합니다.
        """
        if prev_high is None:
            return False

        from myweb.models import ThemeEntrySignal

        try:
            return ThemeEntrySignal.objects.filter(
                user=self.user,
                date=tz.localtime().date(),
                stock_code=config.stock_code,
                prev_high=prev_high,
                executed=True,
            ).exists()
        except Exception as e:
            # 조회 실패로 매매를 막지는 않되, 중복 진입 위험을 남기지 않도록 보수적으로 차단
            print(f"[{config.stock_name}] 중복 진입 확인 오류: {e}")
            return True

    def _cycle_confirmed_capital(self, config: TradingConfig) -> float | None:
        """이번 사이클에 조회한 이 전략 계좌의 확정원금. 없으면 None."""
        balances = getattr(self, "_cycle_balances", None) or {}
        try:
            balance = balances.get(self._credential_for(config).token_cache_key)
            return float(balance["ConfirmedCapital"]) if balance else None
        except (KisCredentialError, KeyError, TypeError, ValueError):
            return None

    def _theme_entry_context(
        self, config: TradingConfig, current_price: float, decision
    ) -> dict:
        """진입 판정 맥락(테마 등락률·당일 집계)과 게이트·필터 판정을 모읍니다.

        조회가 실패하면 게이트를 적용하지 않고(매매를 막지 않음) 사유만 로그로 남긴다.
        """
        from dolpha.theme_surge.entry_context import load_daily_stats, load_theme_context
        from dolpha.theme_surge.entry_gates import (
            check_risk_gates,
            evaluate_quality_filters,
            load_entry_gate_settings,
        )
        from dolpha.theme_surge.shadow_rules import FLAGS_KEY, evaluate_shadow_rules

        now = tz.localtime()
        context = {
            "tics_id": 0, "theme_name": "", "theme_fluctuation": None,
            "day_trade_seq": None, "day_realized_losses": None,
            "gate_flags": {}, "block_reason": "",
        }
        try:
            theme = load_theme_context(config.stock_code, now)
            stats = load_daily_stats(self.user, now)
            gate = check_risk_gates(
                load_entry_gate_settings(getattr(self.user, "trading_defaults", None)),
                now.time(), stats, self._cycle_confirmed_capital(config),
            )
            quality = evaluate_quality_filters(
                theme.fluctuation, decision.volume_ratio, current_price, decision.prev_high,
            )
        except Exception as e:  # noqa: BLE001 — 맥락 조회 실패가 매매를 막아선 안 된다
            print(f"[{config.stock_name}] 진입 맥락 조회 오류(게이트 미적용): {e}")
            return context

        # 개선안 ①~③ 섀도 — 기록만 하고 block_reason 에는 절대 반영하지 않는다.
        try:
            shadow = evaluate_shadow_rules(
                current_price, decision.prev_high, decision.pullback_low,
                now.time(), self._cycle_confirmed_capital(config),
            )
        except Exception as e:  # noqa: BLE001 — 섀도 계산 실패가 매매에 영향 주면 안 된다
            print(f"[{config.stock_name}] 섀도 규칙 계산 오류: {e}")
            shadow = {"error": str(e)[:200]}

        context.update(
            tics_id=theme.tics_id,
            theme_name=theme.theme_name,
            theme_fluctuation=theme.fluctuation,
            day_trade_seq=stats.rounds_started + 1,
            day_realized_losses=stats.realized_losses,
            gate_flags={
                "risk": gate.flags,
                "quality": quality.flags,
                "theme_slot": theme.slot_time,
                FLAGS_KEY: shadow,
            },
            block_reason=gate.reason or quality.reason,
        )
        return context

    def _save_theme_entry_signal(
        self, config: TradingConfig, current_price: float, decision, context: dict | None = None
    ) -> None:
        """진입 조건 판정 결과를 타임라인용으로 저장합니다."""
        from myweb.models import ThemeEntrySignal, ThemeLeaderCandidate

        try:
            now = tz.localtime()
            if context is None:
                candidate = (
                    ThemeLeaderCandidate.objects.filter(
                        date=now.date(), stock_code=config.stock_code
                    )
                    .order_by("-slot_time")
                    .first()
                )
                context = {
                    "tics_id": candidate.tics_id if candidate else 0,
                    "theme_name": candidate.theme_name if candidate else "",
                }

            self._last_theme_signal = ThemeEntrySignal.objects.create(
                user=self.user,
                date=now.date(),
                checked_at=now,
                tics_id=context.get("tics_id") or 0,
                theme_name=context.get("theme_name") or "",
                theme_fluctuation=context.get("theme_fluctuation"),
                day_trade_seq=context.get("day_trade_seq"),
                day_realized_losses=context.get("day_realized_losses"),
                gate_flags=context.get("gate_flags") or {},
                stock_code=config.stock_code,
                stock_name=config.stock_name,
                price=current_price,
                prev_high=decision.prev_high,
                pullback_low=decision.pullback_low,
                pullback_pct=decision.pullback_pct,
                volume_ratio=decision.volume_ratio,
                foreign_net_buy=decision.foreign_net_buy,
                has_pullback=decision.has_pullback,
                has_breakout=decision.has_breakout,
                has_foreign_buying=decision.has_foreign_buying,
                passed=decision.passed,
                reason=decision.reason[:300],
            )
        except Exception as e:
            print(f"[{config.stock_name}] 진입 시그널 저장 오류: {e}")

    def _mark_theme_signal_executed(self, config: TradingConfig) -> None:
        """직전에 저장한 진입 시그널을 '실제 매수 실행됨'으로 표시합니다."""
        signal = getattr(self, "_last_theme_signal", None)
        if signal is None or signal.stock_code != config.stock_code:
            return
        try:
            signal.executed = True
            signal.save(update_fields=["executed"])
        except Exception as e:
            print(f"[{config.stock_name}] 진입 시그널 실행 표시 오류: {e}")
        finally:
            self._last_theme_signal = None

    def check_pyramiding_conditions(
        self, config: TradingConfig, current_price: float, holding_qty: int
    ) -> bool:
        """피라미딩 추가 진입 조건을 체크합니다."""
        try:
            pyramid_count   = config.pyramiding_count or 0
            pyramid_entries = config.pyramiding_entries or []
            current_count   = self.get_entry_count(config)

            if pyramid_count <= 0 or not pyramid_entries:
                return False
            if current_count > pyramid_count:
                print(f"[{config.stock_name}] 피라미딩 횟수 초과")
                return False

            # 실제 체결가를 기준가로 사용 (entry_point는 트리거 가격이므로 부적합)
            from myweb.models import TradeEntry as _TradeEntry
            initial_entry = _TradeEntry.objects.filter(
                trading_config=config,
                entry_type="INITIAL",
                status="FILLED",
            ).order_by("-filled_at").first()
            base_price = float(initial_entry.filled_price) if initial_entry else config.entry_point
            if not base_price:
                return False

            next_idx = current_count - 1  # INITIAL을 제외한 피라미딩 인덱스 (0-based)
            if next_idx >= len(pyramid_entries):
                return False

            entry_str = str(pyramid_entries[next_idx]).strip()
            if not entry_str:
                return False

            mode = config.trading_mode

            # T배수 트리거 (급등테마주 분할 진입)
            if config.strategy_type == "theme_surge" and self._uses_theme_exit(config):
                if not self._theme_entry_stage_allowed(config):
                    return False
                t_value = config.theme_t_value
                if not t_value or t_value <= 0:
                    return False
                threshold_price = base_price + t_value * float(entry_str)
                print(
                    f"[{config.stock_name}] 분할진입 체크(T배수):"
                    f" 목표가={threshold_price:,.0f}, 현재가={current_price:,.0f}"
                )
                return current_price >= threshold_price

            if mode == "manual":
                # % 기반 피라미딩
                threshold_pct = float(entry_str.lstrip("+")) / 100.0
                change_pct    = (current_price - base_price) / base_price
                print(
                    f"[{config.stock_name}] 피라미딩 체크:"
                    f" 상승률={change_pct*100:.2f}%, 목표={threshold_pct*100:.2f}%"
                )
                return change_pct >= threshold_pct

            else:  # atr
                atr = self.get_atr(config.stock_code)
                if atr is None or atr <= 0:
                    return False
                multiplier     = float(entry_str)
                threshold_price = base_price + atr * multiplier
                print(
                    f"[{config.stock_name}] ATR 피라미딩:"
                    f" ATR={atr:.2f}, 목표가={threshold_price:,.0f}"
                )
                return current_price >= threshold_price

        except Exception as e:
            print(f"[{config.stock_name}] 피라미딩 조건 체크 오류: {e}")
            return False

    # ──────────────────────────────────────────────
    # 청산 조건 체크
    # ──────────────────────────────────────────────

    def _get_trailing_stop_settings(self, config: TradingConfig) -> tuple[bool, float, float]:
        """
        user의 TradingDefaults에서 트레일링 스탑 설정을 읽어 반환합니다.

        Returns:
            (use_trailing_stop, trailing_stop_trigger, trailing_stop_value)
            trailing_stop_trigger: 트레일링 발동 조건 (manual이면 %, atr이면 ATR 배수)
            trailing_stop_value:   트레일링 스탑 거리 (manual이면 %, atr이면 ATR 배수)
        """
        try:
            defaults = self.user.trading_defaults
            if config.trading_mode == "manual":
                return (
                    defaults.manual_use_trailing_stop,
                    defaults.manual_trailing_stop_trigger,
                    defaults.manual_trailing_stop_percent,
                )
            else:
                return (
                    defaults.turtle_use_trailing_stop,
                    defaults.turtle_trailing_stop_trigger,
                    defaults.turtle_trailing_stop_percent,
                )
        except Exception:
            return False, 0.0, 0.0

    def _calc_peak_from_ohlcv(self, config: TradingConfig) -> float | None:
        """
        매수 첫 체결일 이후의 OHLCV High 최대값을 반환합니다.
        엔진 중단 기간의 고점 누락을 보정하기 위해 사용합니다.
        """
        try:
            first_entry = (
                TradeEntry.objects.filter(
                    trading_config=config,
                    trade_type="BUY",
                    status="FILLED",
                )
                .order_by("filled_at")
                .first()
            )
            if first_entry is None or first_entry.filled_at is None:
                return None

            start_date = first_entry.filled_at.strftime("%Y%m%d")
            end_date = GetNowDateStr("KRX", "BAR")

            area = "KRX" if len(config.stock_code) == 6 and config.stock_code.isdigit() else "NYSE"
            df = GetOhlcv(area, config.stock_code, start_date=start_date, end_date=end_date)
            if df is None or df.empty or "high" not in df.columns:
                return None

            peak = float(df["high"].max())
            return peak if peak > 0 else None
        except Exception as e:
            print(f"[TradingEngine] OHLCV 고점 계산 실패 ({config.stock_code}): {e}")
            return None

    def _sync_trailing_stop_peaks(self) -> None:
        """
        매일 첫 사이클에서 보유 중인 모든 설정의 trailing_stop_peak_price를
        OHLCV 실제 최고가와 대조하여 뒤처져 있는 경우 자동으로 상향 동기화(Self-Healing)합니다.
        (엔진 다운타임 등으로 장중 고점이 누락되는 현상을 원천 방지)
        """
        today_str = tz.localtime().strftime("%Y-%m-%d")
        if TradingEngine._peak_sync_date == today_str:
            return
        TradingEngine._peak_sync_date = today_str

        for config in self.trading_configs:
            # 보유 중인 설정만 대상
            if not self._buy_entries(config).exists():
                continue
            try:
                ohlcv_peak = self._calc_peak_from_ohlcv(config)
                if ohlcv_peak is not None and (
                    config.trailing_stop_peak_price is None
                    or ohlcv_peak > config.trailing_stop_peak_price
                ):
                    old_peak = config.trailing_stop_peak_price
                    config.trailing_stop_peak_price = ohlcv_peak
                    config.save(update_fields=["trailing_stop_peak_price"])
                    print(
                        f"[{config.stock_name}] 일일 고점 동기화 보정: "
                        f"{old_peak} → {ohlcv_peak:,.0f}원"
                    )
            except Exception as e:
                print(f"[{config.stock_name}] 일일 고점 동기화 실패 (무시): {e}")

    def _update_peak_price(self, config: TradingConfig, current_price: float):
        """
        현재가 또는 당일 수집된 분봉 최고가가 기존 고점보다 높으면 peak_price를 갱신합니다.
        peak_price가 None(미초기화)이면 OHLCV 고점으로 초기화하고,
        그래도 None이면 현재가를 초기값으로 사용합니다.
        """
        # 당일 수집된 분봉의 최고가도 확인하여 장중 찰나의 급등 고점이 누락되지 않도록 방어
        try:
            today_bar_max = StockMinuteOhlcv.objects.filter(
                stock_code=config.stock_code,
                bar_datetime__date=tz.localtime().date(),
            ).aggregate(Max("high"))["high__max"] or 0.0
            effective_price = max(current_price, float(today_bar_max))
        except Exception:
            effective_price = current_price

        if config.trailing_stop_peak_price is None:
            # OHLCV로 매수 이후 실제 고점 계산
            ohlcv_peak = self._calc_peak_from_ohlcv(config)
            new_peak = max(ohlcv_peak, effective_price) if ohlcv_peak else effective_price
            config.trailing_stop_peak_price = new_peak
            config.save(update_fields=["trailing_stop_peak_price"])
        elif effective_price > config.trailing_stop_peak_price:
            config.trailing_stop_peak_price = effective_price
            config.save(update_fields=["trailing_stop_peak_price"])

    def check_exit_conditions(
        self,
        config: TradingConfig,
        current_price: float,
        holding_info: dict,
    ) -> tuple[bool, str | None]:
        """
        트레일링 스탑 / 고정 손절 / 익절 조건을 체크합니다.

        트레일링 스탑 동작 방식:
          - Phase 1 (수익 < stop_loss): 고정 손절만 동작
          - Phase 2 (수익 >= stop_loss): 트레일링 발동
              stop_line = max(avg_price, peak * (1 - stop_pct))  # manual
              stop_line = max(avg_price, peak - atr * stop_mul)  # atr

        Returns:
            (should_exit, reason_str)
        """
        try:
            holding_qty = holding_info["qty"]
            if holding_qty <= 0:
                return False, None

            # 급등테마주는 데이 트레이딩 전용 청산 규칙(눌림저점 손절 · nT 익절 ·
            # N봉 최저점 트레일링 · 당일 강제청산)을 따른다
            if self._uses_theme_exit(config):
                should_exit, reason, _ = self.check_theme_surge_exit(
                    config, current_price, holding_info
                )
                return should_exit, reason

            stock_code  = config.stock_code
            mode        = config.trading_mode
            # manual 모드: stop_loss는 퍼센트(기본 8%), atr 모드: ATR 배수(기본 2.0)
            stop_loss   = config.stop_loss or (8.0 if mode == "manual" else 2.0)
            take_profit = config.take_profit or 24.0

            avg_price   = holding_info["avg_price"]

            # 보유 중이면 트레일링 스탑 여부와 무관하게 항상 고점 갱신
            self._update_peak_price(config, current_price)

            # 트레일링 스탑 설정 조회
            use_trailing_stop, trailing_stop_trigger, trailing_stop_value = self._get_trailing_stop_settings(config)

            if use_trailing_stop:
                peak = config.trailing_stop_peak_price

                if mode == "manual":
                    stop_pct = stop_loss / 100.0
                    trailing_activated = (peak >= avg_price * (1 + trailing_stop_trigger / 100.0))
                    if trailing_activated:
                        stop_line = max(avg_price, peak * (1 - trailing_stop_value / 100.0))
                        print(
                            f"[{config.stock_name}] 트레일링 스탑 활성:"
                            f" peak={peak:,.0f}, stop_line={stop_line:,.0f},"
                            f" current={current_price:,.0f}"
                        )
                        if current_price <= stop_line:
                            return True, "트레일링스탑"
                    else:
                        # 트레일링 미발동 → 고정 손절
                        if current_price <= avg_price * (1 - stop_pct):
                            return True, "손절"

                else:  # atr
                    atr = self.get_atr(stock_code)
                    if atr is not None:
                        trailing_activated = (peak >= avg_price + atr * trailing_stop_trigger)
                        if trailing_activated:
                            stop_line = max(avg_price, peak - atr * trailing_stop_value)
                            print(
                                f"[{config.stock_name}] ATR 트레일링 스탑 활성:"
                                f" peak={peak:,.0f}, ATR={atr:.1f},"
                                f" stop_line={stop_line:,.0f}, current={current_price:,.0f}"
                            )
                            if current_price <= stop_line:
                                return True, "트레일링스탑"
                        else:
                            if current_price <= avg_price - atr * stop_loss:
                                return True, "ATR 손절"

            else:
                # 트레일링 스탑 미사용 → 고정 손절만
                if mode == "manual":
                    profit_pct = (current_price - avg_price) / avg_price * 100.0
                    if profit_pct <= -stop_loss:
                        return True, "손절"
                else:
                    atr = self.get_atr(stock_code)
                    if atr is not None:
                        if current_price <= avg_price - atr * stop_loss:
                            return True, "ATR 손절"

            # 익절 체크 (공통)
            if mode == "manual":
                profit_pct = (current_price - avg_price) / avg_price * 100.0
                if profit_pct >= take_profit:
                    return True, "익절"
            else:
                atr = self.get_atr(stock_code)
                if atr is not None and current_price >= avg_price + atr * take_profit:
                    return True, "ATR 익절"

            return False, None

        except Exception as e:
            print(f"[{config.stock_name}] 청산 조건 체크 오류: {e}")
            return False, None

    # ──────────────────────────────────────────────
    # 급등테마주 전용 청산
    # ──────────────────────────────────────────────

    @staticmethod
    def _roll_overnight_caches(today: date_cls) -> None:
        """KST 날짜가 바뀌면 보유일·오버나이트 판정 캐시를 비운다."""
        stamp = today.isoformat()
        if TradingEngine._overnight_cache_date != stamp:
            TradingEngine._overnight_cache_date = stamp
            TradingEngine._overnight_decision = {}
            TradingEngine._days_held_cache = {}

    def _theme_days_held(self, config: TradingConfig) -> int:
        """첫 매수 체결일부터 오늘(KST)까지의 보유 거래일 수 (당일 진입이면 1).

        결과는 (config.id, KST date) 단위로 캐시한다 — 매 사이클 달력 루프와
        휴장일 조회를 반복하지 않도록.
        """
        today = tz.localdate()
        self._roll_overnight_caches(today)
        cached = TradingEngine._days_held_cache.get(config.id)
        if cached is not None:
            return cached

        first = self._buy_entries(config).first()
        if not first or not first.filled_at:
            days = 1
        else:
            from dolpha.theme_surge.exit_finalizer import count_trading_days

            days = count_trading_days(tz.localtime(first.filled_at).date(), today)

        TradingEngine._days_held_cache[config.id] = days
        return days

    def _pending_force_exit_failure(self, config: TradingConfig, now: datetime) -> bool:
        """이번 보유 기간 중 강제청산이 가격조회 실패로 무산된 기록이 남아있는가.

        exit_finalizer 가 이 기록을 오버나이트로 덮어쓰지 않고 보존하므로,
        장 마감 실패가 발생한 다음 거래일부터 이 함수가 True 를 반환해
        복구 청산을 강제한다.
        """
        from myweb.models import ThemeExitSignal

        first = self._buy_entries(config).first()
        if not first or not first.filled_at:
            return False
        start = tz.localtime(first.filled_at).date()
        today = now.date()
        if today <= start:
            return False
        return ThemeExitSignal.objects.filter(
            user=self.user, stock_code=config.stock_code,
            decision="force_exit_failed", date__gte=start, date__lt=today,
        ).exists()

    def _handle_price_fetch_failure(self, config: TradingConfig, error: Exception) -> None:
        """현재가 조회 실패를 처리한다.

        급등테마주 전략이 강제청산 시각 이후라면, 청산 판정 자체가 이번 사이클에
        실행되지 않고 조용히 넘어가므로 별도로 기록을 남겨야 다음 거래일에
        복구 청산(_pending_force_exit_failure)이 동작하고, exit_finalizer 가
        이를 정상 오버나이트로 오인해 덮어쓰지 않는다.
        """
        print(f"[{config.stock_name}] 현재가 조회 실패 — 건너뜀: {error}")
        if not self._uses_theme_exit(config):
            return

        settings = self._theme_exit_settings()
        now = tz.localtime()
        if not (settings.force_exit_enabled and now.time() >= settings.force_exit_time):
            return

        from myweb.models import ThemeExitSignal

        try:
            ThemeExitSignal.objects.update_or_create(
                user=self.user, date=now.date(), stock_code=config.stock_code,
                defaults={
                    "checked_at": now,
                    "stock_name": config.stock_name,
                    "force_exit_time": settings.force_exit_time,
                    "decision": "force_exit_failed",
                    "reason": f"강제청산 시각 현재가 조회 실패: {error}"[:300],
                },
            )
        except Exception as e:  # noqa: BLE001 — 기록 실패가 매매를 막아선 안 된다
            print(f"[{config.stock_name}] 강제청산 실패 기록 오류: {e}")

    def _theme_overnight_signal(
        self, config: TradingConfig, settings: "ExitSettings", now: datetime, days_held: int
    ):
        """강제청산 시각의 수급 조건을 실시간 평가한 OvernightSignal 을 반환합니다.

        평가 대상이 아니면(오버나이트 미사용·시각 이전·보유기간 만료) None.
        하루 한 번만 평가하고 (config.id, KST date)로 캐시한다 — 매 사이클 재평가로
        결정이 뒤집히거나 KIS 매매동향을 반복 호출하지 않도록.
        """
        if not settings.overnight_enabled:
            return None
        if now.time() < settings.force_exit_time:
            return None
        # 보유기간 상한에 도달했으면 어차피 만료 강제청산 — 조회 불필요
        if days_held >= settings.overnight_max_days:
            return None

        self._roll_overnight_caches(tz.localdate())
        cached = TradingEngine._overnight_decision.get(config.id)
        if cached is not None:
            return cached

        from dolpha.theme_surge.overnight import OvernightSignal, evaluate_overnight_signal

        try:
            signal = evaluate_overnight_signal(
                config.stock_code,
                settings.overnight_conditions,
                settings.overnight_min_count,
            )
        except Exception as e:  # noqa: BLE001 — 조회 실패 시 안전하게 청산
            from types import MappingProxyType

            signal = OvernightSignal(
                available=False, met=MappingProxyType({}), met_count=0,
                required=settings.overnight_min_count, should_hold=False,
                detail=f"판정 오류: {e}",
            )

        TradingEngine._overnight_decision[config.id] = signal
        print(
            f"[{config.stock_name}] 오버나이트 판정({days_held}일차): {signal.detail}"
            f" → {'익일 이월' if signal.should_hold else '당일 청산'}"
        )
        return signal

    @staticmethod
    def _classify_exit_decision(decision, overnight_signal, days_held: int) -> str:
        """강제청산 시각의 판정을 타임라인 표시용 카테고리로 분류합니다."""
        reason = decision.reason or ""
        if decision.should_exit:
            if "보유기간 만료" in reason:
                return "max_days"
            if "손절" in reason:
                return "stop_loss"
            if "트레일링" in reason:
                return "trailing"
            if decision.stage is not None or (0 < decision.sell_pct < 100):
                return "staged"
            return "force_exit"
        if overnight_signal is not None and overnight_signal.should_hold:
            return "overnight"
        return "hold"

    def _record_theme_exit_signal(
        self, config: TradingConfig, settings: "ExitSettings", now: datetime,
        days_held: int, decision, overnight_signal,
    ) -> None:
        """강제청산 시각의 청산/이월 판정을 ThemeExitSignal 로 기록합니다 (타임라인용).

        (user, date, stock_code) 당 1행이며 장중 마지막 판정으로 갱신된다.
        """
        from myweb.models import ThemeEntrySignal, ThemeExitSignal

        today = tz.localdate()
        category = self._classify_exit_decision(decision, overnight_signal, days_held)

        meta = (
            ThemeEntrySignal.objects
            .filter(user=self.user, stock_code=config.stock_code, date=today)
            .order_by("-checked_at")
            .values("tics_id", "theme_name")
            .first()
        ) or {}

        fields = {
            "checked_at": now,
            "tics_id": meta.get("tics_id", 0),
            "theme_name": meta.get("theme_name", ""),
            "stock_name": config.stock_name,
            "force_exit_time": settings.force_exit_time,
            "days_held": days_held,
            "decision": category,
            "reason": (decision.reason or "")[:300],
            "overnight_evaluated": overnight_signal is not None,
            "overnight_available": bool(overnight_signal and overnight_signal.available),
            "overnight_conditions": list(settings.overnight_conditions),
            "overnight_met": dict(overnight_signal.met) if overnight_signal else {},
            "overnight_met_count": overnight_signal.met_count if overnight_signal else 0,
            "overnight_required": overnight_signal.required if overnight_signal else 0,
            "overnight_detail": (overnight_signal.detail if overnight_signal else "")[:500],
        }
        try:
            ThemeExitSignal.objects.update_or_create(
                user=self.user, date=today, stock_code=config.stock_code,
                defaults=fields,
            )
        except Exception as e:  # noqa: BLE001 — 기록 실패가 매매를 막아선 안 된다
            print(f"[{config.stock_name}] 청산 판정 기록 실패: {e}")

    @staticmethod
    def _theme_effective_stop(
        config: TradingConfig, settings: "ExitSettings", avg_price: float, days_held: int
    ) -> tuple[float | None, str]:
        """이번 판정에 쓸 손절가와 그 이름.

        익일 이후(이월된 포지션)는 손절가를 평단(본전)으로 올린다 (docs/13 Phase 1-4).
        config 의 원래 손절가는 R 산출 기준이므로 덮어쓰지 않고 판정 시점에만 적용한다.
        """
        stop = config.theme_pullback_low
        if (
            settings.overnight_breakeven_stop
            and days_held >= 2
            and avg_price > 0
            and (stop is None or avg_price > stop)
        ):
            return avg_price, "이월 본전"
        return stop, "눌림저점"

    def _evaluate_theme_exit(
        self, config: TradingConfig, current_price: float, holding_info: dict
    ):
        """급등테마주 청산 판정을 1회 수행하고 결과를 캐시합니다.

        check_exit_conditions 와 check_staged_exit 가 같은 사이클에서 연달아
        호출되므로, 봉 조회를 두 번 하지 않도록 (config.id, 현재가) 기준으로 캐시합니다.
        """
        from dolpha.theme_surge.exit_rules import (
            ExitDecision,
            evaluate_exit,
            fetch_bars,
            is_trailing_triggered,
            trailing_stop_line,
        )
        from dolpha.theme_surge.overnight import apply_profit_cushion, unrealized_r

        cache_key = (config.id, current_price)
        cached = getattr(self, "_theme_exit_cache", None)
        if cached and cached[0] == cache_key:
            return cached[1]

        avg_price = holding_info["avg_price"]
        settings = self._theme_exit_settings()
        now = tz.localtime()

        # 이 보유 기간 중 강제청산이 가격조회 실패로 무산된 적이 있으면, 다른 판정보다
        # 우선해서 즉시 전량 청산한다 — 의도된 오버나이트가 아니라 사고로 남은 포지션이므로.
        if self._pending_force_exit_failure(config, now):
            decision = ExitDecision(True, 100.0, "전일 강제청산 실패 복구청산(가격조회 오류)")
            self._theme_exit_cache = (cache_key, decision)
            return decision

        # 보유 중이면 항상 고점을 갱신해야 트레일링 발동 판정이 성립한다
        self._update_peak_price(config, current_price)

        # nT 초과 도달 여부를 기록해 둔다 (한 번 시작하면 되돌리지 않는다)
        if not config.theme_trailing_started and is_trailing_triggered(
            settings, avg_price, config.theme_t_value, config.trailing_stop_peak_price
        ):
            config.theme_trailing_started = True
            config.save(update_fields=["theme_trailing_started"])
            print(
                f"[{config.stock_name}] 트레일링 추적 시작"
                f" ({settings.trailing_start_t:g}T 초과)"
            )

        # 봉 조회는 추적이 시작된 뒤에만 필요하다
        trailing_line = None
        if settings.use_trailing and config.theme_trailing_started:
            try:
                bars = fetch_bars(config.stock_code, settings, now)
                trailing_line = trailing_stop_line(settings, bars)
            except Exception as e:
                print(f"[{config.stock_name}] 트레일링 최저점 조회 실패: {e}")

        # 오버나이트가 꺼져 있으면 보유일 계산·수급 조회를 아예 건너뛴다 (기존 동작 유지)
        if settings.overnight_enabled:
            days_held = self._theme_days_held(config)
            overnight_signal = self._theme_overnight_signal(config, settings, now, days_held)
        else:
            days_held, overnight_signal = 1, None
        if overnight_signal is not None:
            # 수급이 충족돼도 평가수익 쿠션이 없으면 이월하지 않는다 (docs/13 Phase 1-3).
            # R 은 항상 진입 시 확정한 원래 손절가 기준 — 본전 손절로 바뀐 뒤에도 흔들리지 않게.
            overnight_signal = apply_profit_cushion(
                overnight_signal,
                unrealized_r(avg_price, current_price, config.theme_pullback_low),
                settings.overnight_min_profit_r,
            )
        overnight_hold = bool(overnight_signal and overnight_signal.should_hold)
        stop_price, stop_label = self._theme_effective_stop(config, settings, avg_price, days_held)

        try:
            decision = evaluate_exit(
                settings,
                avg_price=avg_price,
                current_price=current_price,
                stop_price=stop_price,
                stop_label=stop_label,
                t_value=config.theme_t_value,
                peak_price=config.trailing_stop_peak_price,
                completed_stages=list(config.staged_exit_completed_stages or []),
                trailing_started=config.theme_trailing_started,
                trailing_line=trailing_line,
                now=now,
                days_held=days_held,
                overnight_hold=overnight_hold,
            )
        except Exception as e:
            print(f"[{config.stock_name}] 급등테마주 청산 판정 오류: {e}")
            decision = ExitDecision(False)

        # 강제청산 시각 이후면 이 사이클의 판정(청산/이월)을 타임라인용으로 기록한다
        if settings.force_exit_enabled and now.time() >= settings.force_exit_time:
            self._record_theme_exit_signal(
                config, settings, now, days_held, decision, overnight_signal
            )

        self._theme_exit_cache = (cache_key, decision)
        return decision

    def check_theme_surge_exit(
        self, config: TradingConfig, current_price: float, holding_info: dict
    ) -> tuple[bool, str | None, int | None]:
        """급등테마주 전량 청산(손절·트레일링·강제청산) 여부를 판정합니다.

        분할 익절(부분 매도)은 여기서 걸러 내고 check_staged_exit 가 처리합니다.

        Returns:
            (should_exit, reason, stage) — 전량 청산이 아니면 (False, None, None)
        """
        if holding_info["qty"] <= 0:
            return False, None, None

        decision = self._evaluate_theme_exit(config, current_price, holding_info)
        if decision.should_exit and decision.sell_pct >= 100 and decision.stage is None:
            return True, decision.reason, None
        return False, None, None

    def _theme_staged_exit(
        self, config: TradingConfig, current_price: float
    ) -> tuple[int | None, float, str]:
        """급등테마주 nT 분할 익절 차수를 반환합니다.

        마지막 차수까지 도달했는데 트레일링을 쓰지 않는다면 잔량을 전량 정리한다.

        Returns:
            (차수, 청산 비율%, 사유). 해당 없으면 (None, 0, "")
        """
        # 같은 사이클의 check_exit_conditions 가 이미 판정해 둔 결과를 재사용한다.
        # 보유 수량이 0이면 그쪽에서 아예 판정하지 않으므로 캐시도 비어 있다.
        cached = getattr(self, "_theme_exit_cache", None)
        if not cached or cached[0] != (config.id, current_price):
            return None, 0, ""

        decision = cached[1]
        if not decision.should_exit or decision.stage is None:
            return None, 0, ""

        settings = self._theme_exit_settings()
        sell_pct = decision.sell_pct
        # 마지막 차수 + 트레일링 미사용 → 남길 이유가 없으므로 전량 정리
        if not settings.use_trailing and decision.stage == len(settings.stages):
            sell_pct = 100.0

        return decision.stage, sell_pct, decision.reason

    # ──────────────────────────────────────────────
    # 분할 익절 조건 체크
    # ──────────────────────────────────────────────

    def _get_ohlcv_enough(self, stock_code: str, min_periods: int):
        """분할 익절 지표 계산에 필요한 OHLCV 데이터를 반환합니다."""
        calendar_days = min_periods * 3
        end_date   = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=calendar_days)).strftime("%Y-%m-%d")
        return GetOhlcv("KRX", stock_code, start_date=start_date, end_date=end_date)

    def _mark_staged_exit_stage(self, config: TradingConfig, stage: int):
        """해당 단계를 완료 목록에 기록합니다.

        급등테마주는 1분 사이에 2차·3차를 한꺼번에 통과할 수 있어 도달한 최고
        차수만 실행하므로, 건너뛴 하위 차수도 함께 완료 처리해 재실행을 막는다.
        """
        completed = list(config.staged_exit_completed_stages or [])

        if self._uses_theme_exit(config):
            merged = sorted(set(completed) | set(range(1, stage + 1)))
            if merged != completed:
                config.staged_exit_completed_stages = merged
                config.save(update_fields=["staged_exit_completed_stages"])
            return

        if stage not in completed:
            completed.append(stage)
            config.staged_exit_completed_stages = completed
            config.save(update_fields=["staged_exit_completed_stages"])

    def _check_ma_staged_exit(
        self, config: TradingConfig, defaults, completed: list, max_stage: int, current_price: float = 0.0
    ) -> tuple[int | None, float, str]:
        """이동평균선 하회 분할 익절 체크."""
        stages = [
            (1, defaults.ma_stage1_period, defaults.ma_stage1_sell_pct),
            (2, defaults.ma_stage2_period, defaults.ma_stage2_sell_pct),
            (3, defaults.ma_stage3_period, defaults.ma_stage3_sell_pct),
        ]
        max_period = max(p for _, p, _ in stages)
        df = self._get_ohlcv_enough(config.stock_code, max_period)
        if df is None or len(df) < max_period:
            return None, 0.0, ""

        if not current_price:
            current_price = float(KIS.GetCurrentPrice(config.stock_code, self._credential_for(config)))

        for stage_num, period, sell_pct in stages[:max_stage]:
            if stage_num in completed:
                continue
            ma = df["close"].rolling(window=period).mean().iloc[-1]
            if current_price < ma:
                reason = f"MA{period}하회_{stage_num}단계"
                print(f"[{config.stock_name}] {reason}: 현재={current_price:,.0f}, MA={ma:,.0f}")
                return stage_num, sell_pct, reason

        return None, 0.0, ""

    def _check_dc_staged_exit(
        self, config: TradingConfig, defaults, completed: list, max_stage: int
    ) -> tuple[int | None, float, str]:
        """데드크로스 분할 익절 체크 (단기 MA가 장기 MA 아래로 돌파)."""
        stages = [
            (1, defaults.dc_stage1_short, defaults.dc_stage1_long, defaults.dc_stage1_sell_pct),
            (2, defaults.dc_stage2_short, defaults.dc_stage2_long, defaults.dc_stage2_sell_pct),
            (3, defaults.dc_stage3_short, defaults.dc_stage3_long, defaults.dc_stage3_sell_pct),
        ]
        max_period = max(max(s, l) for _, s, l, _ in stages)
        df = self._get_ohlcv_enough(config.stock_code, max_period + 2)
        if df is None or len(df) < max_period + 2:
            return None, 0.0, ""

        for stage_num, short, long, sell_pct in stages[:max_stage]:
            if stage_num in completed:
                continue
            short_ma = df["close"].rolling(window=short).mean()
            long_ma  = df["close"].rolling(window=long).mean()
            # 데드크로스: 전봉 short >= long, 현재봉 short < long
            if (short_ma.iloc[-2] >= long_ma.iloc[-2]) and (short_ma.iloc[-1] < long_ma.iloc[-1]):
                reason = f"데드크로스{short}/{long}_{stage_num}단계"
                print(
                    f"[{config.stock_name}] {reason}:"
                    f" MA{short}={short_ma.iloc[-1]:,.0f}, MA{long}={long_ma.iloc[-1]:,.0f}"
                )
                return stage_num, sell_pct, reason

        return None, 0.0, ""

    def _check_nl_staged_exit(
        self, config: TradingConfig, defaults, completed: list, max_stage: int, current_price: float = 0.0
    ) -> tuple[int | None, float, str]:
        """N일 신저가 분할 익절 체크."""
        stages = [
            (1, defaults.nl_stage1_days, defaults.nl_stage1_sell_pct),
            (2, defaults.nl_stage2_days, defaults.nl_stage2_sell_pct),
            (3, defaults.nl_stage3_days, defaults.nl_stage3_sell_pct),
        ]
        max_days = max(d for _, d, _ in stages)
        df = self._get_ohlcv_enough(config.stock_code, max_days + 1)
        if df is None or len(df) < max_days + 1:
            return None, 0.0, ""

        if not current_price:
            current_price = float(KIS.GetCurrentPrice(config.stock_code, self._credential_for(config)))

        for stage_num, days, sell_pct in stages[:max_stage]:
            if stage_num in completed:
                continue
            # 직전 days 거래일의 저가 최솟값 (오늘 제외)
            past_low = df["low"].iloc[-(days + 1):-1].min()
            if current_price < past_low:
                reason = f"{days}일신저가_{stage_num}단계"
                print(f"[{config.stock_name}] {reason}: 현재={current_price:,.0f}, {days}일저가={past_low:,.0f}")
                return stage_num, sell_pct, reason

        return None, 0.0, ""

    def check_staged_exit(
        self, config: TradingConfig, current_price: float = 0.0
    ) -> tuple[int | None, float, str]:
        """
        분할 익절 조건을 체크합니다.

        트레일링 스탑이 ON이면 3단계(100% 매도)는 체크하지 않습니다.
        트레일링 스탑이 최종 청산을 담당합니다.

        Returns:
            (stage_number, sell_pct, reason) 또는 (None, 0.0, "")
        """
        try:
            defaults = self.user.trading_defaults
        except Exception:
            return None, 0.0, ""

        # 급등테마주 분할 익절은 nT 기준이라 이동평균/데드크로스 체계와 다르다.
        # check_exit_conditions 에서 이미 판정되므로 여기서는 그 결과를 그대로 쓴다.
        if self._uses_theme_exit(config):
            return self._theme_staged_exit(config, current_price)

        exit_type = defaults.staged_exit_type
        if exit_type == "none":
            return None, 0.0, ""

        completed = list(config.staged_exit_completed_stages or [])
        use_trailing_stop = self._get_trailing_stop_settings(config)[0]
        # 트레일링 스탑 ON → 3단계(전량) 스킵, 트레일링 스탑이 최종 청산
        max_stage = 2 if use_trailing_stop else 3

        # 모든 단계가 이미 완료된 경우
        if all(s in completed for s in range(1, max_stage + 1)):
            return None, 0.0, ""

        try:
            if exit_type == "ma":
                return self._check_ma_staged_exit(config, defaults, completed, max_stage, current_price)
            elif exit_type == "dead_cross":
                return self._check_dc_staged_exit(config, defaults, completed, max_stage)
            elif exit_type == "new_low":
                return self._check_nl_staged_exit(config, defaults, completed, max_stage, current_price)
        except Exception as e:
            print(f"[{config.stock_name}] 분할 익절 체크 오류: {e}")

        return None, 0.0, ""

    def _apply_risk_neutral_pyramiding_stop(
        self,
        config: TradingConfig,
        current_entry: TradeEntry,
        fill: dict | None,
    ) -> None:
        """피라미딩(추가매수) 체결 후 손절가를 최소 1차 매수가 또는 신규 평단가(Break-even) 이상으로 상향합니다.

        추가 매수로 인해 포지션 규모가 커진 상태에서 급락이 발생할 경우
        원금 손실이 확대되는 위험을 원천 차단(Risk-Neutralization)하기 위해:
        1. 1차 매수 체결가와 피라미딩 후 신규 평단가 중 높은 가격을 목표 손절가로 설정.
        2. 테마 전략(theme_surge): config.theme_pullback_low 상향 조정.
        3. 일반 전략(manual/atr): 신규 평단가 대비 손절 비율(stop_loss %) 상향(손절폭 축소) 조정.
        4. 현재 TradeEntry의 stop_price 필드 갱신.
        """
        try:
            # 1. 이전 매수 체결 이력 확인
            buys = list(self._buy_entries(config))
            if not buys:
                return

            first_entry = buys[0]
            first_buy_price = float(first_entry.filled_price) if first_entry.filled_price else float(first_entry.order_price)

            # 2. 신규 평단가 산출
            pos = self._config_net_position(config)
            new_avg_price = pos.avg_price
            if new_avg_price <= 0:
                if fill and fill.get("avg_price"):
                    new_avg_price = float(fill["avg_price"])
                else:
                    new_avg_price = float(current_entry.filled_price or current_entry.order_price)

            if first_buy_price <= 0 or new_avg_price <= 0:
                return

            # 최소 1차 매수가 또는 신규 평단가(Break-even) 이상으로 손절가 설정
            target_neutral_stop = max(first_buy_price, new_avg_price)

            # 3. 전략별 손절 기준 상향
            if self._uses_theme_exit(config):
                # 급등테마주는 진입 시 확정한 눌림저점 손절을 유지한다 — 본전으로
                # 올리면 손절폭이 노이즈 수준(<1%)으로 좁아져 정상 등락에 털린다.
                return
            else:
                mode = config.trading_mode
                if mode == "manual":
                    # manual 모드에서는 신규 평단가 대비 target_neutral_stop 이탈 시 손절되도록 stop_loss 퍼센트 조정
                    # stop_line = avg_price * (1 - stop_loss / 100)
                    # target_neutral_stop 이상이 되도록 하려면:
                    # stop_loss_pct <= (avg_price - target_neutral_stop) / avg_price * 100
                    if target_neutral_stop >= new_avg_price:
                        # 평단가 이상(또는 본전)에서 즉시 방어: 손절폭을 0.0%(본전)으로 상향
                        new_stop_loss_pct = 0.0
                    else:
                        new_stop_loss_pct = max(0.0, (new_avg_price - target_neutral_stop) / new_avg_price * 100.0)

                    current_stop_loss = config.stop_loss if config.stop_loss is not None else 8.0
                    if new_stop_loss_pct < current_stop_loss:
                        config.stop_loss = round(new_stop_loss_pct, 2)
                        config.save(update_fields=["stop_loss"])
                        order_log(
                            f"[피라미딩 리스크 중립화] {config.stock_name}({config.stock_code}) "
                            f"Manual 손절폭 축소: {current_stop_loss:.2f}% → {config.stop_loss:.2f}% "
                            f"(목표 손절가 {target_neutral_stop:,.0f}원 이상 방어)"
                        )
                elif mode == "atr":
                    atr_val = self.get_atr(config.stock_code)
                    if atr_val and atr_val > 0:
                        # stop_line = avg_price - atr * stop_loss
                        # target_neutral_stop 방어를 위해 stop_loss 배수 축소
                        if target_neutral_stop >= new_avg_price:
                            new_stop_loss_mul = 0.0
                        else:
                            new_stop_loss_mul = max(0.0, (new_avg_price - target_neutral_stop) / atr_val)

                        current_stop_loss = config.stop_loss if config.stop_loss is not None else 2.0
                        if new_stop_loss_mul < current_stop_loss:
                            config.stop_loss = round(new_stop_loss_mul, 2)
                            config.save(update_fields=["stop_loss"])
                            order_log(
                                f"[피라미딩 리스크 중립화] {config.stock_name}({config.stock_code}) "
                                f"ATR 손절배수 축소: {current_stop_loss:.2f} → {config.stop_loss:.2f} ATR "
                                f"(목표 손절가 {target_neutral_stop:,.0f}원 이상 방어)"
                            )

            # 4. 현재 체결된 TradeEntry의 stop_price 필드 갱신
            current_entry.stop_price = Decimal(str(round(target_neutral_stop, 2)))
            current_entry.save(update_fields=["stop_price"])

        except Exception as e:
            order_log(f"[피라미딩 리스크 중립화 실패] {config.stock_name}({config.stock_code}): {e}")

    # ──────────────────────────────────────────────
    # 매수 주문 실행
    # ──────────────────────────────────────────────

    def execute_buy_order(
        self, config: TradingConfig, amount: float, current_price: float
    ) -> bool:
        """
        시장가 매수를 실행하고 TradeEntry를 DB에 저장합니다.

        Args:
            config: TradingConfig 인스턴스
            amount: 매수 금액(원)
            current_price: 사이클에서 미리 조회한 현재가
        Returns:
            성공 여부
        """
        stock_code = config.stock_code
        stock_name = config.stock_name

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 매도 주문 차단")
            self.last_sell_error = "일일 손실한도 도달로 전체 매매가 중지되었습니다."
            return False

        if self._is_kill_switch_active():
            print(f"[{stock_name}] 전역 킬스위치 활성화 — 신규 매수 주문 차단")
            return False

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 신규 매수 주문 차단")
            return False

        try:
            buy_qty = int(amount / current_price)

            if buy_qty <= 0:
                print(f"[{stock_name}] 매수 수량 0 — 투자금액 부족: {amount:,.0f}원")
                return False

            # 주문 직전 실시간 가용현금 재검증 — 사이클 내 캐시가 있으면 재사용하고,
            # 주문 성공 후 캐시를 무효화해 연속 매수 시에만 실시간 재조회한다.
            try:
                cred = self._credential_for(config)
                account_key = cred.token_cache_key
                cached_bal = getattr(self, "_cycle_balances", {}).get(account_key)
                if cached_bal is not None:
                    remain_cash = float(cached_bal["RemainMoney"])
                else:
                    remain_cash = float(KIS.GetBalance(cred)["RemainMoney"])
            except Exception as e:
                print(f"[{stock_name}] 실시간 잔고 재확인 실패: {e} — 매수 취소")
                return False
            if amount > remain_cash:
                print(
                    f"[{stock_name}] 가용 현금 부족 — 필요={amount:,.0f}원,"
                    f" 실시간 가용={remain_cash:,.0f}원 — 매수 취소"
                )
                return False

            # select_for_update로 config 행 잠금 — 동시 사이클에서 동일 종목 중복 매수 방지
            # 잠금 후 entry_count를 재조회하여 race condition으로 인한 중복 진입을 방지
            # 주의: KIS API 호출을 트랜잭션 내에 포함하므로 DB 커넥션이 API 응답 시까지 유지됨
            #       (백그라운드 스케줄러 전용이므로 짧은 대기 허용)
            with transaction.atomic():
                config = TradingConfig.objects.select_for_update().get(pk=config.pk)

                # 잠금 후 진입 차수 재확인 — 동시 사이클이 먼저 매수했을 경우를 방어
                entry_count = self.get_entry_count(config)
                max_entries = (config.pyramiding_count or 0) + 1
                if entry_count >= max_entries:
                    print(
                        f"[{stock_name}] 락 획득 후 재검증: 피라미딩 한도 초과"
                        f" ({entry_count}/{max_entries}) — 매수 취소"
                    )
                    return False
                entry_type = "INITIAL" if entry_count == 0 else "PYRAMIDING"

                # ATR 은 주문 '전에' 구한다. 주문 뒤에 DB 조회를 하면 그 조회가 실패했을 때
                # 이미 체결된 주문까지 롤백에 휩쓸려 기록이 통째로 사라진다.
                atr_val = self.get_atr(stock_code)

                # KIS 시장가 매수 주문
                result = KIS.MakeBuyMarketOrder(stock_code, buy_qty, self._credential_for(config))
                if result is None:
                    err_msg = _pop_order_error("buy")
                    order_log(
                        f"[매수실패] {stock_name}({stock_code}) {buy_qty}주"
                        f" @ {current_price:,.0f}원 — {err_msg or '사유 미상'}"
                    )
                    TradeEntry.objects.create(
                        user=self.user, trading_config=config,
                        stock_code=stock_code, stock_name=stock_name,
                        trade_type="BUY", entry_type=entry_type,
                        order_quantity=buy_qty, order_price=Decimal(str(current_price)),
                        filled_quantity=0, filled_price=Decimal("0"),
                        filled_amount=Decimal("0"), status="FAILED",
                        note=f"KIS 매수 주문 실패: {err_msg}"[:255], ordered_at=tz.now(),
                    )
                    # 매수 실패 알림
                    telegram_notifier.notify_failure_async(
                        "매수", stock_name, stock_code, err_msg, self.user, config, tz.now()
                    )
                    return False

                # 체결은 되돌릴 수 없다. DB 기록보다 먼저 파일 로그를 남겨 두어야
                # 이후 트랜잭션이 롤백되더라도 "주문이 나갔다"는 사실이 보존된다.
                order_log(
                    f"[매수접수] {stock_name}({stock_code}) {buy_qty}주"
                    f" @ {current_price:,.0f}원 유형={entry_type}"
                    f" 주문번호={result.get('OrderNum2')}"
                )

                # 손절 참고가 계산
                if config.trading_mode == "manual":
                    stop_pct   = (config.stop_loss or 8.0) / 100.0
                    stop_price = Decimal(str(current_price * (1 - stop_pct)))
                elif atr_val:
                    stop_mul   = config.stop_loss or 2.0
                    stop_price = Decimal(str(current_price - atr_val * stop_mul))
                else:
                    stop_price = None

                entry = TradeEntry.objects.create(
                    user            = self.user,
                    trading_config  = config,
                    stock_code      = stock_code,
                    stock_name      = stock_name,
                    trade_type      = "BUY",
                    entry_type      = entry_type,
                    order_no        = result["OrderNum2"],
                    order_quantity  = buy_qty,
                    order_price     = Decimal(str(current_price)),
                    filled_quantity = 0,  # 실제 체결값 확인 전까지 0으로 초기화
                    filled_price    = Decimal("0"),
                    filled_amount   = Decimal("0"),
                    status          = "SUBMITTED",  # 체결 확인 전까지 SUBMITTED
                    atr_value       = atr_val,
                    stop_price      = stop_price,
                    ordered_at      = tz.now(),
                    filled_at       = tz.now(),
                )

                # 매수 주문 성공 시 해당 계좌의 사이클 잔고 캐시 무효화
                getattr(self, "_cycle_balances", {}).pop(account_key, None)

                # 아래 부가 작업은 실패해도 '체결 기록'을 무효로 만들면 안 된다.
                # 예외가 atomic 블록을 빠져나가면 방금 만든 TradeEntry 까지 롤백되어
                # 실제로는 보유 중인데 장부에 없는 유령 포지션이 된다.
                try:
                    # 트레일링 스탑 고점: 신규 진입이면 진입가로 강제 초기화(과거 이력 잔여값 방지),
                    # 피라미딩이면 고점 상향 (평균가가 올라가므로 고점도 최신 진입가 기준으로 유지)
                    if entry_type != "PYRAMIDING":
                        config.trailing_stop_peak_price = current_price
                        config.save(update_fields=["trailing_stop_peak_price"])
                    elif config.trailing_stop_peak_price is None or current_price > config.trailing_stop_peak_price:
                        config.trailing_stop_peak_price = current_price
                        config.save(update_fields=["trailing_stop_peak_price"])

                    # TradingSummary HOLDING 레코드 생성/갱신
                    # (매수 시점에도 호출해야 _update_peak_stats가 동작함)
                    self._update_trading_summary(config, stock_code, stock_name)
                except Exception as e:  # noqa: BLE001
                    order_log(
                        f"[매수후처리실패] {stock_name}({stock_code}) — 체결 기록은 유지: {e}"
                    )

            order_log(
                f"[매수완료] {stock_name}({stock_code}) {buy_qty}주 @ {current_price:,.0f}원"
                f" 유형={entry_type} 주문번호={result['OrderNum2']}"
            )

            # 커밋된 뒤에 실제 체결을 확인해 장부를 실측값으로 보정한다.
            # 확인을 트랜잭션 안에서 하면 조회 지연·실패가 체결 기록까지 롤백시킨다.
            fill = self._apply_fill_to_entry(config, entry, result["OrderNum2"], buy_qty)

            # 부분체결이면 미체결 잔량을 취소해 장부와 계좌를 일치시킨다.
            # 취소 실패 시에는 잔량이 나중에 체결될 수 있으므로 _reconcile_pending_buy_fills 가
            # 재조회로 보정한다(order_quantity > filled_quantity 로 남겨 둔다).
            if fill and fill["remain_qty"] > 0:
                fill, _ = self._cancel_remainder(config, entry, fill, buy_qty)

            if fill and fill["filled_qty"] == 0:
                # 취소 확인된 0체결 — 보유가 생기지 않았으므로 진입 흔적을 되돌린다.
                config.trailing_stop_peak_price = None
                config.save(update_fields=["trailing_stop_peak_price"])
                order_log(f"[매수무체결] {stock_name}({stock_code}) {buy_qty}주 전량 미체결 — 취소됨")
                return False

            # 피라미딩(추가매수)인 경우 리스크 중립화(Risk-Neutral Stop) 적용:
            # 2차 이상 매수 체결 시 손절가를 최소 1차 매수가 또는 신규 평단가 이상으로 상향 조정
            if entry_type == "PYRAMIDING":
                self._apply_risk_neutral_pyramiding_stop(config, entry, fill)

            # 체결 반영 후 요약을 갱신한다 (접수 시점엔 SUBMITTED 라 집계에 안 잡힌다)
            self._update_trading_summary(config, stock_code, stock_name)

            # 매수 성공 알림 (실체결 수량/평균가로 보정)
            notify_qty = fill["filled_qty"] if fill and fill["filled_qty"] else buy_qty
            notify_price = fill["avg_price"] if fill and fill["avg_price"] else current_price
            telegram_notifier.notify_buy_async(
                stock_name, stock_code, config.strategy_type,
                notify_qty, notify_price, self.user, config, tz.now()
            )
            return True

        except Exception as e:
            print(f"[{stock_name}] 매수 주문 오류: {e}")
            traceback.print_exc()
            # 주문 접수 이후에 터진 예외라면 체결은 살아 있고 DB 기록만 롤백됐을 수 있다.
            # 조용히 넘어가면 장부에 없는 유령 포지션이 되므로 파일 로그로 남긴다.
            order_log(
                f"[매수오류] {stock_name}({stock_code}) — 체결 여부 확인 필요"
                f" (기록 롤백 가능성): {e}"
            )
            # 매수 예외 알림
            telegram_notifier.notify_failure_async(
                "매수", stock_name, stock_code, str(e), self.user, config, tz.now()
            )
            return False

    # ──────────────────────────────────────────────
    # 매도 주문 실행
    # ──────────────────────────────────────────────

    def _get_stop_loss_order_type(self, config: TradingConfig) -> str:
        """손절 주문 방식을 반환합니다 ('market' 또는 'ioc', 기본 'market')."""
        import os

        val = (
            getattr(config, "stop_loss_order_type", None)
            or getattr(getattr(self, "defaults", None), "stop_loss_order_type", None)
            or os.environ.get("STOP_LOSS_ORDER_TYPE", "market")
        )
        return val.lower() if isinstance(val, str) and val.lower() in ("market", "ioc") else "market"

    def _log_stop_loss_gap(
        self, config: TradingConfig, avg_price: float | None, current_price: float, reason: str
    ) -> None:
        """1분 사이클 사이 갭 하락으로 손절가를 이탈한 경우 갭 폭을 기록합니다."""
        if not current_price or current_price <= 0:
            return
        stop_line = None
        if getattr(config, "theme_pullback_low", None):
            stop_line = float(config.theme_pullback_low)
        elif avg_price and config.stop_loss and config.trading_mode == "manual":
            stop_line = avg_price * (1.0 - float(config.stop_loss) / 100.0)
        if stop_line and stop_line > 0 and current_price < stop_line:
            gap_pct = (stop_line - current_price) / stop_line * 100.0
            if gap_pct >= 0.3:
                order_log(
                    f"[갭손절] {config.stock_name}({config.stock_code}) "
                    f"손절가={stop_line:,.0f}원 → 현재가={current_price:,.0f}원 "
                    f"(갭 -{gap_pct:.2f}%, 사유: {reason})"
                )

    def execute_sell_order(
        self,
        config: TradingConfig,
        reason: str = "",
        current_price: float = 0.0,
        holding_info: dict | None = None,
    ) -> bool:
        """
        보유 전량을 시장가로 매도하고 TradeEntry를 DB에 저장합니다.
        BUY 체결 기록을 'CANCELLED' 상태로 변경하여 포지션 종료를 표시합니다.

        Args:
            config: TradingConfig 인스턴스
            reason: 매도 사유 (예: "손절", "익절")
            current_price: 사이클에서 미리 조회한 현재가
            holding_info: 사이클에서 캐싱한 보유 정보 {"qty": int, "avg_price": float}
        Returns:
            성공 여부
        """
        stock_code = config.stock_code
        stock_name = config.stock_name

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 매도 주문 차단")
            self.last_sell_error = "일일 손실한도 도달로 전체 매매가 중지되었습니다."
            return False

        if self._is_kill_switch_active():
            print(f"[{stock_name}] 전역 킬스위치 활성화 — 신규 매수 주문 차단")
            return False

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 신규 매수 주문 차단")
            return False

        try:
            holding_qty = holding_info["qty"] if holding_info else 0

            if holding_qty <= 0:
                print(f"[{stock_name}] 보유 수량 없음 — 매도 스킵")
                self.last_sell_error = "보유 수량이 없습니다."
                return False

            # 매도 사유 → entry_type 매핑
            if reason == "트레일링스탑":
                entry_type = "TRAILING_STOP"
            elif "손절" in reason:
                entry_type = "STOP_LOSS"
            elif "익절" in reason:
                entry_type = "EXIT_FULL"
            else:
                entry_type = "EXIT_FULL"

            sell_amount = current_price * holding_qty

            # 평균가 조회 (holding_info 우선, 없으면 DB fallback)
            avg_price = (
                holding_info["avg_price"]
                if holding_info and holding_info["avg_price"] > 0
                else self.get_average_price(config)
            )

            profit_loss = None
            profit_loss_pct = None
            if avg_price:
                cost         = avg_price * holding_qty
                profit_loss  = sell_amount - cost
                profit_loss_pct = profit_loss / cost * 100.0 if cost > 0 else 0.0

            # 손절 주문 방식 선택 (기본: market, 옵션: ioc)
            sell_order_type = "market"
            if entry_type == "STOP_LOSS":
                sell_order_type = self._get_stop_loss_order_type(config)
                self._log_stop_loss_gap(config, avg_price, current_price, reason)

            if self._is_sell_retry_blocked(config):
                order_log(
                    f"[매도백오프] {stock_name}({stock_code}) 연속 매도 실패로 백오프 대기 중"
                )
                if not getattr(self, "_sell_backoff_notified", set()).__contains__(config.id):
                    if not hasattr(self, "_sell_backoff_notified"):
                        self._sell_backoff_notified = set()
                    self._sell_backoff_notified.add(config.id)
                    telegram_notifier.notify_failure_async(
                        "매도", stock_name, stock_code,
                        "연속 매도 실패로 백오프 대기 진입 (수동 확인 권장)",
                        self.user, config, tz.now(),
                    )
                return False

            # KIS 매도 주문 (손절 IOC 옵션 또는 기본 시장가)
            if sell_order_type == "ioc":
                result = KIS.MakeSellIOCOrder(stock_code, holding_qty, 0, self._credential_for(config))
            else:
                result = KIS.MakeSellMarketOrder(stock_code, holding_qty, self._credential_for(config))
            if result is None:
                err_msg = _pop_order_error("sell")
                self.last_sell_error = err_msg or "증권사 매도 주문 접수 실패"
                order_log(
                    f"[매도실패] {stock_name}({stock_code}) {holding_qty}주"
                    f" @ {current_price:,.0f}원 ({reason}) — {err_msg or '사유 미상'}"
                )
                TradeEntry.objects.create(
                    user=self.user, trading_config=config,
                    stock_code=stock_code, stock_name=stock_name,
                    trade_type="SELL", entry_type=entry_type,
                    order_quantity=holding_qty, order_price=Decimal(str(current_price)),
                    filled_quantity=0, filled_price=Decimal("0"),
                    filled_amount=Decimal("0"), status="FAILED",
                    note=f"KIS 매도 주문 실패 ({reason}): {err_msg}"[:255], ordered_at=tz.now(),
                )
                # 매도 실패 알림
                telegram_notifier.notify_failure_async(
                    "매도", stock_name, stock_code, err_msg, self.user, config, tz.now()
                )
                # 40240000 (모의투자 잔고내역 없음) 수신 시 실제 잔고 재조회 후 0이면 포지션 정리
                if err_msg and ("40240000" in err_msg or "잔고내역이 없습니다" in err_msg):
                    self._invalidate_cycle_holdings(config)
                    try:
                        cred = self._credential_for(config)
                        my_stocks = KIS.GetMyStockList(cred)
                        if my_stocks is not None:
                            actual_qty = self._get_account_qty_for_strategy(config, my_stocks)
                            if actual_qty == 0:
                                order_log(
                                    f"[잔고없음정리] {stock_name}({stock_code}) 40240000 수신 후 재조회 잔고=0 — 포지션 정리"
                                )
                                self._reconcile_partial_fills(config)
                                with transaction.atomic():
                                    self._deactivate_config(config)
                                    self._update_trading_summary(config, stock_code, stock_name)
                    except Exception as e:  # noqa: BLE001
                        order_log(f"[잔고재조회실패] {stock_name}({stock_code}) {e}")
                return False

            self.last_sell_error = ""
            now = tz.now()

            # 매수와 같은 이유로, DB 기록 전에 체결 사실부터 파일에 남긴다.
            order_log(
                f"[매도접수] {stock_name}({stock_code}) {holding_qty}주"
                f" @ {current_price:,.0f}원 ({reason})"
                f" 주문번호={result.get('OrderNum2')}"
            )

            with transaction.atomic():
                # SELL TradeEntry 생성 — 초기값은 추정, 나중에 _apply_fill_to_entry로 실제값 반영
                entry = TradeEntry.objects.create(
                    user            = self.user,
                    trading_config  = config,
                    stock_code      = stock_code,
                    stock_name      = stock_name,
                    trade_type      = "SELL",
                    entry_type      = entry_type,
                    order_no        = result["OrderNum2"],
                    order_quantity  = holding_qty,
                    order_price     = Decimal(str(current_price)),
                    filled_quantity = 0,  # 실제 체결값 확인 전까지 0으로 초기화
                    filled_price    = Decimal("0"),
                    filled_amount   = Decimal("0"),
                    profit_loss     = Decimal(str(profit_loss)) if profit_loss is not None else None,
                    profit_loss_percent = profit_loss_pct,
                    status          = "SUBMITTED",  # 체결 확인 전까지 SUBMITTED
                    note            = reason,
                    ordered_at      = now,
                    filled_at       = now,
                )

                # TradingSummary 업데이트
                self._update_trading_summary(config, stock_code, stock_name)

            # 실제 체결을 확인해 장부를 보정한다. 접수 수량 그대로 '전량 청산'으로
            # 단정하면, 부분체결로 잔량이 남았는데도 설정이 비활성화되어 손절·강제청산이
            # 멈춘 채 방치된다(실제로 그렇게 유령 포지션이 생겼다).
            fill = self._apply_fill_to_entry(config, entry, result["OrderNum2"], holding_qty)

            # 부분체결 미달 시 재주문 시도
            # (잔량은 먼저 취소하고, 계좌 실보유 한도 안에서만 재주문한다)
            ordered_qty = holding_qty
            retry_fills: list[dict] = []
            fill, remaining_after_retry = self._settle_sell_remainder(
                config, entry, fill, ordered_qty, current_price, entry_type, reason,
                avg_price=avg_price, retry_fills=retry_fills,
            )

            fully_exited = (fill is not None
                            and fill["filled_qty"] > 0
                            and not remaining_after_retry)

            # 손익도 실체결 수량·평균가로 다시 계산한다 (추정 체결가로 남기지 않는다)
            if fill and fill["filled_qty"] > 0 and avg_price:
                self._record_sell_entry_profit_loss(entry, fill, avg_price)

            total_sold_qty, weighted_price, profit_loss, profit_loss_pct = (
                self._aggregate_sell_execution(
                    fill, retry_fills, avg_price, holding_qty, current_price,
                    profit_loss, profit_loss_pct,
                )
            )
            holding_qty = total_sold_qty
            current_price = weighted_price

            if fully_exited:
                # 매도 체결 후 보유 캐시 무효화 — _deactivate_config가 최신 계좌 잔고를 조회하도록 함
                self._invalidate_cycle_holdings(config)
                # 이전 단계(분할 익절 등)에서 부분체결로 고정된 SELL 엔트리가 있으면
                # 비활성화 전에 재조회해 보정한다 — 그렇지 않으면 config가 비활성화된
                # 뒤로는 _reconcile_positions(활성 설정만 순회)가 다시는 못 고친다.
                # KIS 재조회는 외부 I/O이므로 트랜잭션 밖에서 먼저 처리한다.
                self._reconcile_partial_fills(config)
                with transaction.atomic():
                    # 포지션 청산 — BUY 엔트리 CANCELLED, 상태 리셋, 비활성화
                    deactivated = self._deactivate_config(config)
                    self._update_trading_summary(config, stock_code, stock_name)
                if not deactivated:
                    order_log(
                        f"[청산미완료] {stock_name}({stock_code}) 체결은 전량이나 계좌에 잔량이"
                        f" 남아 있어 설정을 유지합니다 — 수동 확인 필요"
                    )
                    telegram_notifier.notify_failure_async(
                        "매도", stock_name, stock_code,
                        "전량 체결 후에도 계좌 잔량 존재 — 수동 확인 필요",
                        self.user, config, tz.now(),
                    )
            else:
                # 체결 반영 후 요약을 갱신한다 (접수 시점 집계는 체결 0 이었다)
                self._update_trading_summary(config, stock_code, stock_name)
                remain = (ordered_qty - fill["filled_qty"]) if fill else holding_qty
                order_log(
                    f"[청산미완료] {stock_name}({stock_code}) 잔여 {remain}주"
                    f" — 설정을 활성 상태로 유지합니다(다음 사이클에서 재시도)"
                )

            print(
                f"[{stock_name}] 매도 완료: {holding_qty}주 @ {current_price:,.0f}원"
                f" | 손익={profit_loss:+,.0f}원 ({profit_loss_pct:+.2f}%)"
                if profit_loss is not None
                else f"[{stock_name}] 매도 완료: {holding_qty}주 @ {current_price:,.0f}원"
            )
            # 매도 성공 알림
            remain_qty = (
                0 if fully_exited
                else (max(ordered_qty - total_sold_qty, 0) if retry_fills else (fill["remain_qty"] if fill else 0))
            )
            telegram_notifier.notify_sell_async(
                stock_name, stock_code, holding_qty, current_price, avg_price,
                profit_loss, profit_loss_pct, reason, remain_qty, self.user, config, tz.now()
            )
            return True

        except Exception as e:
            print(f"[{stock_name}] 매도 주문 오류: {e}")
            traceback.print_exc()
            self.last_sell_error = str(e)
            order_log(
                f"[매도오류] {stock_name}({stock_code}) — 체결 여부 확인 필요"
                f" (기록 롤백 가능성): {e}"
            )
            # 매도 예외 알림
            telegram_notifier.notify_failure_async(
                "매도", stock_name, stock_code, str(e), self.user, config, tz.now()
            )
            return False

    # ──────────────────────────────────────────────
    # 분할 매도 주문 실행
    # ──────────────────────────────────────────────

    def execute_partial_sell_order(
        self,
        config: TradingConfig,
        sell_pct: float,
        reason: str = "",
        current_price: float = 0.0,
        holding_info: dict | None = None,
    ) -> bool:
        """
        보유 수량의 sell_pct%를 시장가로 매도합니다 (분할 익절용).
        포지션이 완전히 청산되지 않으므로 BUY 엔트리 상태와 트레일링 스탑 고점은 유지됩니다.

        Args:
            config:       TradingConfig 인스턴스
            sell_pct:     현재 보유 수량 대비 매도 비율 (0~100)
            reason:       매도 사유
            current_price: 사이클에서 미리 조회한 현재가
            holding_info: 사이클에서 캐싱한 보유 정보 {"qty": int, "avg_price": float}
        Returns:
            성공 여부
        """
        stock_code = config.stock_code
        stock_name = config.stock_name

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 매도 주문 차단")
            self.last_sell_error = "일일 손실한도 도달로 전체 매매가 중지되었습니다."
            return False

        if self._is_kill_switch_active():
            print(f"[{stock_name}] 전역 킬스위치 활성화 — 신규 매수 주문 차단")
            return False

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 신규 매수 주문 차단")
            return False

        try:
            holding_qty = holding_info["qty"] if holding_info else 0

            if holding_qty <= 0:
                print(f"[{stock_name}] 보유 수량 없음 — 분할 매도 스킵")
                return False

            sell_qty = int(holding_qty * sell_pct / 100.0)
            if sell_qty <= 0:
                print(f"[{stock_name}] 분할 매도 수량 0 — 스킵 (보유={holding_qty}주, 비율={sell_pct:.0f}%)")
                return False
            sell_amount = current_price * sell_qty
            avg_price   = (
                holding_info["avg_price"]
                if holding_info and holding_info["avg_price"] > 0
                else self.get_average_price(config)
            )

            profit_loss = None
            profit_loss_pct = None
            if avg_price:
                cost            = avg_price * sell_qty
                profit_loss     = sell_amount - cost
                profit_loss_pct = profit_loss / cost * 100.0 if cost > 0 else 0.0

            result = KIS.MakeSellMarketOrder(stock_code, sell_qty, self._credential_for(config))
            if result is None:
                err_msg = _pop_order_error("sell")
                order_log(
                    f"[분할매도실패] {stock_name}({stock_code}) {sell_qty}주"
                    f" @ {current_price:,.0f}원 ({reason}) — {err_msg or '사유 미상'}"
                )
                TradeEntry.objects.create(
                    user=self.user, trading_config=config,
                    stock_code=stock_code, stock_name=stock_name,
                    trade_type="SELL", entry_type="EXIT_PARTIAL",
                    order_quantity=sell_qty, order_price=Decimal(str(current_price)),
                    filled_quantity=0, filled_price=Decimal("0"),
                    filled_amount=Decimal("0"), status="FAILED",
                    note=f"KIS 분할매도 주문 실패 ({reason}): {err_msg}"[:255], ordered_at=tz.now(),
                )
                # 분할매도 실패 알림
                telegram_notifier.notify_failure_async(
                    "분할매도", stock_name, stock_code, err_msg, self.user, config, tz.now()
                )
                return False

            now = tz.now()
            order_log(
                f"[분할매도접수] {stock_name}({stock_code}) {sell_qty}주"
                f" @ {current_price:,.0f}원 ({reason}) 주문번호={result.get('OrderNum2')}"
            )
            entry = TradeEntry.objects.create(
                user                = self.user,
                trading_config      = config,
                stock_code          = stock_code,
                stock_name          = stock_name,
                trade_type          = "SELL",
                entry_type          = "EXIT_PARTIAL",
                order_no            = result["OrderNum2"],
                order_quantity      = sell_qty,
                order_price         = Decimal(str(current_price)),
                filled_quantity     = 0,  # 실제 체결값 확인 전까지 0으로 초기화
                filled_price        = Decimal("0"),
                filled_amount       = Decimal("0"),
                profit_loss         = Decimal(str(profit_loss)) if profit_loss is not None else None,
                profit_loss_percent = profit_loss_pct,
                status              = "SUBMITTED",  # 체결 확인 전까지 SUBMITTED
                note                = reason,
                ordered_at          = now,
                filled_at           = now,
            )

            # 분할 매도도 실체결로 보정 — 추정 수량·가격이 익절 이력에 남지 않게 한다
            fill = self._apply_fill_to_entry(config, entry, result["OrderNum2"], sell_qty)

            # 부분체결 미달 시 재주문 시도 (분할 매도도 동일)
            ordered_qty = sell_qty
            retry_fills: list[dict] = []
            fill, remaining_after_retry = self._settle_sell_remainder(
                config, entry, fill, ordered_qty, current_price, "EXIT_PARTIAL", reason,
                avg_price=avg_price, retry_fills=retry_fills,
            )
            # 잔량 재주문까지 모두 끝났다면 주문 수량 전체가 체결된 것이다
            fully_sold_qty = (
                ordered_qty if (fill and fill["filled_qty"] > 0 and not remaining_after_retry)
                else (fill["filled_qty"] if fill else sell_qty)
            )
            if fill and fill["filled_qty"] > 0 and avg_price:
                self._record_sell_entry_profit_loss(entry, fill, avg_price)

            sell_qty, current_price, profit_loss, profit_loss_pct = (
                self._aggregate_sell_execution(
                    fill, retry_fills, avg_price, sell_qty, current_price,
                    profit_loss, profit_loss_pct,
                )
            )

            print(
                f"[{stock_name}] 분할 매도 완료: {sell_qty}주({sell_pct:.0f}%) @ {current_price:,.0f}원"
                + (
                    f" | 손익={profit_loss:+,.0f}원 ({profit_loss_pct:+.2f}%)"
                    if profit_loss is not None
                    else ""
                )
            )

            # 분할 매도로 잔여 수량이 0이 되는 경우 → 전량 청산 처리
            if fully_sold_qty >= holding_qty:
                # 이전 단계에서 부분체결로 고정된 SELL 엔트리가 있으면 비활성화 전에
                # 재조회해 보정한다 (execute_sell_order의 전량청산 분기와 동일한 이유).
                self._reconcile_partial_fills(config)
                if not self._deactivate_config(config):
                    order_log(
                        f"[청산미완료] {stock_name}({stock_code}) 계좌에 잔량이 남아"
                        f" 설정을 유지합니다 — 수동 확인 필요"
                    )

            # 항상 TradingSummary 업데이트
            self._update_trading_summary(config, stock_code, stock_name)

            # 분할매도 성공 알림
            telegram_notifier.notify_partial_sell_async(
                stock_name, stock_code, sell_qty, holding_qty, current_price, avg_price,
                profit_loss, profit_loss_pct, sell_pct, reason, self.user, config, tz.now()
            )
            return True

        except Exception as e:
            print(f"[{stock_name}] 분할 매도 주문 오류: {e}")
            traceback.print_exc()
            # 분할매도 예외 알림
            telegram_notifier.notify_failure_async(
                "분할매도", stock_name, stock_code, str(e), self.user, config, tz.now()
            )
            return False

    # ──────────────────────────────────────────────
    # TradingSummary 업데이트
    # ──────────────────────────────────────────────

    def _update_trading_summary(
        self,
        config: TradingConfig,
        stock_code: str,
        stock_name: str,
    ):
        """TradeEntry 집계를 기반으로 TradingSummary를 생성/갱신합니다."""
        try:
            with transaction.atomic():
                # CLOSED된 과거 TradingSummary에 연결된 entries는 제외 — 재진입 시 별개 포지션으로 취급
                all_entries = TradeEntry.objects.filter(
                    user=self.user, trading_config=config, stock_code=stock_code
                ).exclude(trading_summary__final_status="CLOSED")
                buy_entries  = all_entries.filter(trade_type="BUY",  status__in=["FILLED", "CANCELLED"])
                sell_entries = all_entries.filter(trade_type="SELL", status="FILLED")

                if not buy_entries.exists():
                    return

                total_buy_amount  = int(sum(float(e.filled_amount) for e in buy_entries))
                total_sell_amount = int(sum(float(e.filled_amount) for e in sell_entries))

                entry_count = buy_entries.count()
                exit_count  = sell_entries.count()

                first_entry_date = buy_entries.order_by("filled_at").first()
                first_entry_date = first_entry_date.filled_at if first_entry_date else None

                last_exit_date = sell_entries.order_by("-filled_at").first()
                last_exit_date = last_exit_date.filled_at if last_exit_date else None

                # 보유 일수
                holding_days = 0.0
                if first_entry_date and last_exit_date:
                    holding_days = (last_exit_date - first_entry_date).total_seconds() / 86400.0

                # 현재 보유 여부 — filled_quantity 기반 판정
                # 부분체결이 있어도 filled_qty로 정확히 계산 (order_qty 무시)
                buy_filled_total = int(sum(e.filled_quantity for e in buy_entries))
                sell_filled_total = int(sum(e.filled_quantity for e in sell_entries))
                final_status = "CLOSED" if buy_filled_total == sell_filled_total else "HOLDING"

                # 손익 계산
                # HOLDING(부분 매도): TradeEntry.profit_loss 합계로 실현 손익만 계산
                #   (total_sell - total_buy 방식은 남은 주식 가치를 0으로 처리해 오류 발생)
                # CLOSED(전량 매도): total_sell - total_buy가 정확
                if final_status == "HOLDING":
                    sell_pls = [e.profit_loss for e in sell_entries if e.profit_loss is not None]
                    total_pl = int(sum(float(pl) for pl in sell_pls)) if sell_pls else 0
                else:
                    total_pl = total_sell_amount - total_buy_amount
                pl_pct = total_pl / total_buy_amount * 100.0 if total_buy_amount else 0.0

                # 승률: 이 포지션의 최종 손익 기준 (분할 매도 건 단위가 아닌 포지션 전체)
                win_rate = 100.0 if total_pl > 0 else 0.0

                # max_profit_percent / max_drawdown은 _update_peak_stats()가 실시간 관리하므로 덮어쓰지 않음
                # final_status는 defaults에서 제외 — CLOSED 이후 HOLDING 역전 방지를 위해 별도 처리
                summary, created = TradingSummary.objects.update_or_create(
                    user             = self.user,
                    stock_code       = stock_code,
                    first_entry_date = first_entry_date,
                    defaults=dict(
                        stock_name          = stock_name,
                        last_exit_date      = last_exit_date,
                        total_buy_amount    = total_buy_amount,
                        total_sell_amount   = total_sell_amount,
                        total_profit_loss   = total_pl,
                        profit_loss_percent = pl_pct,
                        holding_days        = holding_days,
                        entry_count         = entry_count,
                        exit_count          = exit_count,
                        trading_mode        = "manual" if config.trading_mode == "manual" else "turtle",
                        win_rate            = win_rate,
                        avg_holding_days    = holding_days,
                    ),
                )

                # final_status 갱신: CLOSED는 한 번 확정되면 HOLDING으로 되돌리지 않음
                if created or summary.final_status != "CLOSED" or final_status == "CLOSED":
                    if summary.final_status != final_status:
                        summary.final_status = final_status
                        summary.save(update_fields=["final_status"])

                # TradeEntry → TradingSummary FK 연결
                all_entries.update(trading_summary=summary)

                print(f"[{stock_name}] TradingSummary 업데이트 완료 (status={final_status})")

        except Exception as e:
            print(f"[{stock_name}] TradingSummary 업데이트 오류: {e}")
            traceback.print_exc()

    def _update_peak_stats(
        self,
        config: TradingConfig,
        current_price: float,
        holding_info: dict,
    ):
        """
        보유 중인 포지션의 현재가 기반으로 TradingSummary의
        max_profit_percent와 max_drawdown을 실시간 업데이트합니다.

        - max_profit_percent : 매매 중 달성한 최고 평가수익률
        - max_drawdown       : 고점 대비 최대 낙폭 (음수 저장, 예: -8.0 = -8%p)
          낙폭 = 최고수익률 - 현재수익률 (수익률 포인트 기준)
        """
        try:
            stock_code  = config.stock_code
            holding_qty = holding_info["qty"]
            avg_price   = holding_info["avg_price"]

            if holding_qty <= 0 or avg_price <= 0:
                return

            current_profit_pct = (current_price - avg_price) / avg_price * 100.0

            summary = TradingSummary.objects.filter(
                user        = self.user,
                stock_code  = stock_code,
                final_status = "HOLDING",
            ).order_by("-created_at").first()

            if summary is None:
                return

            update_fields = []

            # 최고 수익률 갱신 (현재가 수익률 및 config의 peak_price 수익률 중 큰 값 반영)
            peak_price = config.trailing_stop_peak_price
            peak_profit_pct = (
                (peak_price - avg_price) / avg_price * 100.0
                if peak_price and peak_price > 0 and avg_price > 0
                else current_profit_pct
            )
            target_max_profit = max(current_profit_pct, peak_profit_pct)

            if summary.max_profit_percent is None or target_max_profit > summary.max_profit_percent:
                summary.max_profit_percent = target_max_profit
                update_fields.append("max_profit_percent")

            # 고점 대비 낙폭 갱신 (낙폭 = -(고점 - 현재), 음수값이 클수록 낙폭이 큼)
            if summary.max_profit_percent is not None:
                drawdown = current_profit_pct - summary.max_profit_percent  # 음수
                if summary.max_drawdown is None or drawdown < summary.max_drawdown:
                    summary.max_drawdown = drawdown
                    if "max_drawdown" not in update_fields:
                        update_fields.append("max_drawdown")

            if update_fields:
                summary.save(update_fields=update_fields)

        except Exception as e:
            print(f"[{config.stock_name}] 피크 통계 업데이트 오류: {e}")

    # ──────────────────────────────────────────────
    # 시장 운영 시간 체크
    # ──────────────────────────────────────────────

    @staticmethod
    def is_market_open() -> bool:
        """한국 주식시장 운영 시간 여부 (개장일 09:00~15:30).

        주말뿐 아니라 법정공휴일·대체공휴일도 제외한다 (KIS 휴장일 조회 기준).
        """
        from pytz import timezone as pytz_tz

        from dolpha.kis.holiday import is_trading_day

        now = datetime.now(pytz_tz("Asia/Seoul"))
        if not is_trading_day(now.date()):
            return False
        t = now.strftime("%H%M")
        return "0900" <= t < "1530"

    # ──────────────────────────────────────────────
    # 트레이딩 사이클 메인
    # ──────────────────────────────────────────────

    def _collect_prev_minute_bar(self, stock_code: str) -> None:
        """
        현재 시각 기준 1분 전 완성된 분봉을 KIS API에서 단 1페이지(30봉)만 조회해
        직전 봉 및 30봉 내 DB에 없는 확정봉을 함께 저장한다.
        """
        from pytz import timezone as pytz_tz
        from dolpha.kis.minute import GetMinuteOhlcvRecentKR

        try:
            now_kst = datetime.now(pytz_tz("Asia/Seoul"))
            prev_dt = now_kst.replace(second=0, microsecond=0) - timedelta(minutes=1)
            prev_hhmmss = prev_dt.strftime("%H%M%S")

            # 정규장(09:00~15:30) 범위만 저장
            if not ("090000" <= prev_hhmmss <= "153000"):
                return

            # 최신 1페이지(최대 30봉)만 단 1회 조회
            bars = GetMinuteOhlcvRecentKR(stock_code, end_hhmmss=prev_hhmmss)
            if not bars:
                return

            prev_dt_naive = prev_dt.replace(tzinfo=None)
            today_prefix = prev_dt_naive.strftime("%Y-%m-%d")

            candidates: list[tuple[datetime, dict]] = []
            for bar in bars:
                if (bar.get("volume") or 0) <= 0:
                    continue
                raw_dt = bar.get("datetime", "")
                if not raw_dt.startswith(today_prefix):
                    continue
                bar_time = bar.get("time", "")
                if not ("09:00" <= bar_time <= "15:29"):
                    continue
                try:
                    bar_dt_naive = datetime.strptime(raw_dt, "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    continue
                if bar_dt_naive > prev_dt_naive:
                    continue
                candidates.append((bar_dt_naive, bar))

            if not candidates:
                return

            candidate_dts = [dt for dt, _ in candidates]
            existing_dts = set(
                StockMinuteOhlcv.objects.filter(
                    stock_code=stock_code,
                    bar_datetime__in=candidate_dts,
                ).values_list("bar_datetime", flat=True)
            )

            for bar_dt_naive, bar in candidates:
                if bar_dt_naive in existing_dts and bar_dt_naive != prev_dt_naive:
                    continue
                StockMinuteOhlcv.objects.update_or_create(
                    stock_code=stock_code,
                    bar_datetime=bar_dt_naive,
                    defaults={
                        "open": bar["open"],
                        "high": bar["high"],
                        "low": bar["low"],
                        "close": bar["close"],
                        "volume": bar["volume"],
                    },
                )
        except Exception as e:
            print(f"[{stock_code}] 분봉 수집 오류: {e}")

    def _backfill_today_bars(self, stock_code: str) -> bool:
        """
        당일 누락된 분봉을 KIS API로 일괄 채웁니다.
        엔진 재시작 또는 장 시작 직후 호출해 네트워크 장애로 빠진 봉을 복구합니다.

        Returns:
            1봉 이상 upsert 했으면 True, 실패(0봉/예외)면 False.
        """
        try:
            from dolpha.data_quality import backfill_minute_bars
            count = backfill_minute_bars(stock_code)
            if count > 0:
                print(f"[{stock_code}] 분봉 백필 완료: {count}봉 upsert")
                return True
            # 0봉은 KIS 유량 제한·일시 장애일 가능성이 크다. 조용히 넘기면
            # 낡은 분봉으로 진입 판정을 계속하게 되므로 반드시 남긴다.
            print(f"[{stock_code}] 분봉 백필 실패: 0봉 (KIS 응답 없음) — 다음 사이클 재시도")
            return False
        except Exception as e:
            print(f"[{stock_code}] 분봉 백필 오류: {e}")
            return False

    @staticmethod
    def last_bar_age_minutes(stock_code: str) -> float | None:
        """마지막으로 저장된 당일 분봉이 몇 분 전 봉인지 반환합니다.

        Returns:
            경과 분(float). 당일 분봉이 하나도 없으면 None.
        """
        from pytz import timezone as pytz_tz

        kst = pytz_tz("Asia/Seoul")
        now_kst = datetime.now(kst)
        day_start = kst.localize(
            datetime(now_kst.year, now_kst.month, now_kst.day, 0, 0, 0)
        )

        last = (
            StockMinuteOhlcv.objects.filter(
                stock_code=stock_code, bar_datetime__gte=day_start
            )
            .order_by("-bar_datetime")
            .values_list("bar_datetime", flat=True)
            .first()
        )
        if last is None:
            return None
        return (now_kst - last.astimezone(kst)).total_seconds() / 60.0

    def _needs_backfill(self, stock_code: str, now: datetime) -> bool:
        """풀 백필이 필요한 종목인지 판단합니다.

        당일 첫 등장이거나, 마지막 분봉이 낡았는데 재시도 쿨다운도 지난 경우에만 True.
        (쿨다운이 없으면 거래가 뜸한 종목에서 매 사이클 풀 백필이 반복된다)
        """
        attempted_at = self._backfilled_at.get(stock_code)
        if attempted_at is None:
            return True

        if (now - attempted_at).total_seconds() / 60.0 < BACKFILL_STALE_MINUTES:
            return False

        age = self.last_bar_age_minutes(stock_code)
        if age is None or age > BACKFILL_STALE_MINUTES:
            return True

        from dolpha.data_quality import detect_minute_bar_gaps
        return detect_minute_bar_gaps(stock_code, now=now)["has_gap"]

    def _run_backfills(self) -> None:
        """대상 종목의 당일 분봉을 필요한 것만 백필합니다.

        장중에 새로 등록되는 종목(급등테마주 후보 등)은 등록 즉시 과거 분봉을 확보해야
        눌림목·전고점 판정이 가능하므로 첫 등장 시 반드시 백필한다.
        이미 확보한 종목은 분봉이 낡았을 때만 다시 채워 KIS 호출량을 억제한다.
        """
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        if TradingEngine._backfill_done_date != today_str:
            TradingEngine._backfill_done_date = today_str
            TradingEngine._backfilled_at = {}

        # 장 마감 후(15:31 이후) 1회 정리 백필: 쿨다운을 초기화해 당일 중간/마감 누락분을 정리
        if now.strftime("%H:%M") >= "15:31" and TradingEngine._post_close_backfill_date != today_str:
            TradingEngine._post_close_backfill_date = today_str
            TradingEngine._backfilled_at = {}

        done = failed = 0
        for config in self.trading_configs:
            if not self._needs_backfill(config.stock_code, now):
                continue
            if done >= MAX_BACKFILLS_PER_CYCLE:
                print(
                    f"[TradingEngine] 분봉 백필 상한({MAX_BACKFILLS_PER_CYCLE}건) 도달"
                    f" — 나머지는 다음 사이클로 이월"
                )
                break
            done += 1
            if not self._backfill_today_bars(config.stock_code):
                failed += 1
            # 성공·실패 모두 시각을 남긴다 — 실패한 종목은 쿨다운 뒤 다시 시도한다
            TradingEngine._backfilled_at[config.stock_code] = now

        if done:
            print(f"[TradingEngine] 분봉 백필 {done}건 실행 (실패 {failed}건)")

    def _extract_holding_info(self, stock_code: str, my_stocks: list[dict]) -> dict:
        """my_stocks 캐시에서 특정 종목의 보유 정보를 추출합니다."""
        for s in my_stocks:
            if s["StockCode"] == stock_code:
                return {"qty": int(s["StockAmt"]), "avg_price": float(s["StockAvgPrice"])}
        return {"qty": 0, "avg_price": 0.0}

    def _confirm_fill(
        self, config: TradingConfig, order_no: str, stock_code: str, expected_qty: int
    ) -> dict | None:
        """주문번호로 실제 체결 현황을 확인한다.

        접수(rt_cd=0)는 체결이 아니다. 시장가 주문도 호가를 소진하며 나눠 체결되므로
        실제 수량·평균가는 조회로만 알 수 있다. 접수 직후에는 조회에 아직 안 잡히는
        경우가 있어 몇 번 재시도한다.

        Returns:
            체결 현황 dict, 또는 끝내 확인하지 못했으면 None('체결 0' 이 아니라 '미상').
        """
        for attempt in range(FILL_CONFIRM_RETRIES):
            if attempt:
                time.sleep(FILL_CONFIRM_INTERVAL_SEC)
            try:
                fill = KIS.GetOrderFill(
                    order_no, self._credential_for(config), stock_code=stock_code
                )
            except Exception as e:  # noqa: BLE001
                print(f"[{config.stock_name}] 체결 조회 오류: {e}")
                continue
            if fill and fill["filled_qty"] > 0:
                if fill["filled_qty"] < expected_qty:
                    order_log(
                        f"[부분체결] {config.stock_name}({stock_code})"
                        f" {fill['filled_qty']}/{expected_qty}주 체결"
                        f" @ {fill['avg_price']:,}원 (잔여 {fill['remain_qty']}주)"
                    )
                return fill

        order_log(
            f"[체결미확인] {config.stock_name}({stock_code}) 주문 {order_no}"
            f" — 체결 수량을 확인하지 못했습니다(주문수량 {expected_qty}주 기준으로 기록)"
        )
        return None

    def _apply_fill_to_entry(
        self, config: TradingConfig, entry: TradeEntry, order_no: str, expected_qty: int
    ) -> dict | None:
        """SUBMITTED(체결 0)로 기록해 둔 TradeEntry 를 실제 체결값으로 보정한다.

        체결을 끝내 확인하지 못하면(None) 접수 수량 기준 추정치를 FILLED 로 기록한다.
        SUBMITTED/0 으로 남기면 BUY 가 _buy_entries(status=FILLED)에서 빠져 실제
        보유분이 장부에서 사라지고(손절·청산 중단), SELL 은 차감이 안 된다.
        note 에 추정이라는 사실을 남겨 사람이 구분할 수 있게 한다.
        """
        fill = self._confirm_fill(config, order_no, entry.stock_code, expected_qty)
        if fill is None:
            price = entry.order_price or Decimal("0")
            entry.filled_quantity = expected_qty
            entry.filled_price = price
            entry.filled_amount = price * expected_qty
            entry.status = "FILLED"
            entry.note = (f"{entry.note} " if entry.note else "") + "체결 미확인(주문수량 기준 추정)"
            entry.save(update_fields=["filled_quantity", "filled_price", "filled_amount",
                                      "status", "note"])
            return None

        self._write_fill(entry, fill, expected_qty)
        return fill

    @staticmethod
    def _write_fill(
        entry: TradeEntry, fill: dict, expected_qty: int, cancelled_remainder: bool = False
    ) -> None:
        """조회된 체결값을 TradeEntry 에 기록한다.

        부분체결도 status 는 FILLED 로 둔다. 장부 집계 다수가 status="FILLED" 로
        거르므로 PARTIAL 을 쓰면 그 포지션이 집계에서 통째로 사라진다.
        진실은 filled_quantity 가 들고, 부분체결 사실은 note 와 order_log 에 남긴다.
        잔량을 취소했다면 order_quantity 를 체결 수량으로 줄여 '미체결 잔량이 남은
        주문'으로 재조회 대상에 계속 걸리지 않게 한다(원 주문 수량은 note 에 보존).
        """
        filled = fill["filled_qty"]
        price = fill["avg_price"] or float(entry.filled_price or 0)
        entry.filled_quantity = filled
        entry.filled_price = Decimal(str(price if filled else 0))
        entry.filled_amount = Decimal(str(fill["filled_amount"] or price * filled)) if filled else Decimal("0")

        notes = []
        if filled == 0:
            entry.status = "CANCELLED" if cancelled_remainder else "SUBMITTED"
        else:
            entry.status = "FILLED"
            if entry.filled_at is None:
                entry.filled_at = tz.now()
            if filled < expected_qty:
                notes.append(f"부분체결 {filled}/{expected_qty}주")
        if cancelled_remainder and filled < expected_qty:
            notes.append(f"잔량 {expected_qty - filled}주 취소")
            if filled > 0:
                entry.order_quantity = filled
        if notes:
            entry.note = (f"{entry.note} " if entry.note else "") + " ".join(notes)
        entry.save(
            update_fields=["filled_quantity", "filled_price", "filled_amount",
                           "status", "filled_at", "note", "order_quantity"]
        )

    def _cancel_remainder(
        self, config: TradingConfig, entry: TradeEntry, fill: dict, expected_qty: int
    ) -> tuple[dict, bool]:
        """부분체결 주문의 미체결 잔량을 KIS 에서 취소하고 최종 체결값으로 장부를 보정한다.

        잔량 주문은 KIS 에 살아 있다가 나중에 체결된다. 취소하지 않고 재주문하면
        이중 체결(과매도·과매수)이 되고, 장부는 조회 시점 수량에 고정돼 계좌와 어긋난다.

        Returns:
            (fill, resolved). resolved=True 면 주문이 더는 체결될 수 없는 상태
            (취소 확인 또는 이미 전량 체결)이며 fill 은 그 최종 체결값이다.
            False 면 취소 실패·확인 불가 — 호출부는 재주문하지 말고 다음 사이클로 넘길 것.
        """
        cred = self._credential_for(config)
        code = entry.stock_code
        order_no = entry.order_no
        label = f"{config.stock_name}({code}) 주문 {order_no}"

        try:
            accepted = KIS.CancelOrder(order_no, fill.get("org_no", ""), cred)
        except Exception as e:  # noqa: BLE001
            accepted = False
            order_log(f"[취소오류] {label}: {e}")
        cancel_err = "" if accepted else _pop_order_error("cancel")

        # 취소 접수 여부와 무관하게 최종 상태를 다시 읽는다 (취소 실패 사유가
        # '그 사이 전량 체결'일 수 있다).
        final = None
        for attempt in range(CANCEL_CONFIRM_RETRIES):
            if attempt:
                time.sleep(CANCEL_CONFIRM_INTERVAL_SEC)
            try:
                final = KIS.GetOrderFill(order_no, cred, stock_code=code)
            except Exception as e:  # noqa: BLE001
                print(f"[{config.stock_name}] 취소 후 체결 재조회 오류: {e}")
                final = None
            if final and (final.get("cancelled") or final["remain_qty"] == 0):
                break
            if not accepted:
                break  # 취소 실패 시 반복 조회는 의미 없다

        settled = bool(final) and (final.get("cancelled") or final["remain_qty"] == 0)
        if not settled:
            order_log(
                f"[취소실패] {label} — 미체결 잔량이 살아 있을 수 있어 재주문하지 않습니다"
                f" ({cancel_err or ('취소 접수됨, 반영 미확인' if accepted else '사유 미상')})"
            )
            telegram_notifier.notify_failure_async(
                "주문취소", config.stock_name, code,
                f"미체결 잔량 취소 실패: {cancel_err or '반영 미확인'}",
                self.user, config, tz.now(),
            )
            return fill, False

        self._write_fill(entry, final, expected_qty, cancelled_remainder=bool(final.get("cancelled")))
        order_log(
            f"[잔량취소] {label} 최종 체결 {final['filled_qty']}/{expected_qty}주"
        )
        return final, True

    def _sellable_qty(self, config: TradingConfig) -> int | None:
        """계좌 실보유에서 다른 전략 몫을 뺀, 이 전략이 지금 팔 수 있는 수량. 조회 실패 시 None."""
        try:
            cred = self._credential_for(config)
            account_key = cred.token_cache_key
            my_stocks = getattr(self, "_cycle_holdings", {}).get(account_key)
            if my_stocks is None:
                my_stocks = KIS.GetMyStockList(cred)
            return self._get_account_qty_for_strategy(config, my_stocks)
        except Exception as e:  # noqa: BLE001
            order_log(f"[계좌조회실패] {config.stock_name}({config.stock_code}): {e}")
            return None

    @staticmethod
    def _record_sell_entry_profit_loss(
        entry: TradeEntry,
        fill: dict,
        avg_price: float,
    ) -> None:
        """매도 TradeEntry의 profit_loss/profit_loss_percent를 실체결 기준으로 기록한다."""
        sold_qty = fill["filled_qty"]
        if sold_qty <= 0 or not avg_price:
            return
        sold_amount = fill["filled_amount"] or fill["avg_price"] * sold_qty
        cost = avg_price * sold_qty
        pl = sold_amount - cost
        pl_pct = pl / cost * 100.0 if cost > 0 else 0.0
        entry.profit_loss = Decimal(str(pl))
        entry.profit_loss_percent = pl_pct
        entry.save(update_fields=["profit_loss", "profit_loss_percent"])

    @staticmethod
    def _aggregate_sell_execution(
        first_fill: dict | None,
        retry_fills: list[dict],
        avg_price: float,
        default_qty: int,
        default_price: float,
        default_pl: float | None,
        default_pl_pct: float | None,
    ) -> tuple[int, float, float | None, float | None]:
        """첫 주문 + 재주문 체결분을 합산해 총 수량, 가중평균 매도가, 총 손익·수익률을 반환한다."""
        fills = []
        if first_fill and first_fill["filled_qty"] > 0:
            fills.append(first_fill)
        fills.extend(f for f in retry_fills if f and f["filled_qty"] > 0)
        if not fills:
            return default_qty, default_price, default_pl, default_pl_pct

        total_qty = sum(f["filled_qty"] for f in fills)
        total_amount = sum(
            (f["filled_amount"] or (f["avg_price"] or default_price) * f["filled_qty"])
            for f in fills
        )
        weighted_price = total_amount / total_qty if total_qty > 0 else default_price
        if avg_price and total_qty > 0:
            cost = avg_price * total_qty
            total_pl = total_amount - cost
            total_pl_pct = total_pl / cost * 100.0 if cost > 0 else 0.0
        else:
            total_pl = default_pl
            total_pl_pct = default_pl_pct
        return total_qty, weighted_price, total_pl, total_pl_pct

    def _settle_sell_remainder(
        self,
        config: TradingConfig,
        entry: TradeEntry,
        fill: dict | None,
        order_qty: int,
        current_price: float,
        entry_type: str,
        reason: str,
        avg_price: float = 0.0,
        retry_fills: list[dict] | None = None,
    ) -> tuple[dict | None, bool]:
        """매도 부분체결 잔량을 취소한 뒤, 계좌 실보유 한도 안에서만 재주문한다.

        Returns:
            (최종 fill, unresolved). unresolved=True 면 청산이 끝나지 않았다.
        """
        if fill is None or fill["remain_qty"] <= 0:
            return fill, False

        fill, resolved = self._cancel_remainder(config, entry, fill, order_qty)
        if not resolved:
            return fill, True

        remaining = order_qty - fill["filled_qty"]
        if remaining <= 0:
            return fill, False
        return fill, self._retry_sell_order(
            config, remaining, current_price, entry_type, reason,
            avg_price=avg_price, retry_fills=retry_fills,
        )

    def _resolve_holding_info(self, config: TradingConfig, account_info: dict) -> dict:
        """계좌 잔고와 이 전략의 장부를 대조해 '이 전략 몫'의 보유 정보를 만듭니다.

        같은 종목을 여러 전략이 보유하면 계좌 잔고에는 합산 수량이 잡히므로,
        청산·분할익절이 다른 전략 몫까지 팔지 않도록 장부 순보유로 상한을 둔다.
        계좌에 실제로 존재하는 수량도 넘을 수 없다(외부 매도 방어).

        Returns:
            {"qty": 이 전략 몫 수량, "avg_price": 이 전략 평단가}
        """
        db_qty, db_avg = self._config_net_position(config)  # NetPosition 언팩
        if db_qty <= 0:
            return {"qty": 0, "avg_price": 0.0}

        account_qty = account_info["qty"]
        if account_qty == 0:
            # 계좌 스냅샷에 이 종목이 없다(다른 서브계좌·조회 실패·페이지 누락 등).
            # 장부상 보유 중인데 수량을 0으로 깎으면 손절·강제청산이 조용히 스킵되므로,
            # 장부 수량을 신뢰한다. 실제로 계좌에 없으면 매도 주문이 거부되며 로그가 남는다.
            print(
                f"[{config.stock_name}] 계좌 스냅샷에 없음 — 장부 순보유 {db_qty}주로 청산 판정 진행"
            )
            return {"qty": db_qty, "avg_price": db_avg or account_info["avg_price"]}

        if account_qty < db_qty:
            print(
                f"[{config.stock_name}] 계좌 수량({account_qty})이 장부 순보유({db_qty})보다 적음"
                " — 계좌 수량으로 제한"
            )
        return {"qty": min(db_qty, account_qty), "avg_price": db_avg or account_info["avg_price"]}

    def _reconcile_positions(self, holdings_by_account: dict[str, list[dict]]) -> list[dict]:
        """
        실제 계좌 보유 종목과 DB 포지션을 대조하여 불일치 설정을 비활성화하고 차이 리포트를 반환합니다.

        엔진 밖에서 매도가 이루어진 경우(수동 매도, 장애 후 복구 등)
        DB의 is_active 가 True 로 남아 있어도 이 메서드가 정리합니다.

        대상: FILLED BUY 기록이 있으나 실제 계좌에 해당 종목이 없는 설정.

        주의: 전략마다 계좌가 다를 수 있으므로 반드시 "그 전략의 계좌" 보유 목록과
        대조한다. 전 계좌를 합쳐 비교하거나 다른 계좌와 비교하면 멀쩡한 포지션을
        비활성화하게 된다. 조회에 실패한 계좌의 설정은 건드리지 않는다.

        한계: 판정 단위는 여전히 종목코드다. 같은 종목을 두 전략이 보유한 상태에서
        한 전략 몫만 엔진 밖에서 매도되면(계좌엔 나머지 전략 수량이 남아 있음)
        여기서는 감지하지 못한다. 이 경우 _resolve_holding_info 가 장부 순보유와
        계좌 수량 중 작은 값으로 청산 수량을 제한하므로 과매도는 없으나,
        그 전략의 잔여 장부만큼 과소매도(잔량 방치)가 생길 수 있다.
        """
        held_codes_by_account = {
            key: {s["StockCode"] for s in stocks}
            for key, stocks in holdings_by_account.items()
        }
        diffs: list[dict] = []

        for config in list(TradingConfig.objects.filter(user=self.user, is_active=True)):
            if not self._buy_entries(config).exists():
                continue

            try:
                account_key = self._credential_for(config).token_cache_key
            except KisCredentialError as e:
                print(f"[{config.stock_name}] 계좌 확인 불가 — 재조정 건너뜀: {e}")
                continue

            held_codes = held_codes_by_account.get(account_key)
            if held_codes is None:
                # 해당 계좌의 보유 목록을 못 받았다 — 근거 없이 비활성화하지 않는다
                continue

            if config.stock_code not in held_codes:
                ledger_qty = self._config_net_position(config).qty
                print(
                    f"[{config.stock_name}] 계좌에 없는 포지션 감지"
                    f" — DB 정리 후 비활성화 (장부={ledger_qty}주, 계좌=0주)"
                )
                self._reconcile_partial_fills(config)
                self._deactivate_config(config)
                diffs.append({
                    "config_id": config.id,
                    "stock_code": config.stock_code,
                    "stock_name": config.stock_name,
                    "strategy_type": config.strategy_type,
                    "ledger_qty": ledger_qty,
                    "account_qty": 0,
                    "action": "deactivated",
                })

        if diffs:
            lines = [
                f"- {d['stock_name']}({d['stock_code']}) [{d['strategy_type']}]: "
                f"장부 {d['ledger_qty']}주 vs 계좌 0주 -> 비활성화"
                for d in diffs
            ]
            report_text = "\n".join(lines)
            print(f"[ReconcileReport] 불일치 {len(diffs)}건 발견:\n{report_text}")
            telegram_notifier.notify_alert_async("장부-계좌 불일치 감지", report_text)

        self._warn_orphan_positions(held_codes_by_account)
        return diffs

    def _retry_sell_order(
        self,
        config: TradingConfig,
        remaining_qty: int,
        current_price: float,
        entry_type: str,
        reason: str,
        avg_price: float = 0.0,
        retry_fills: list[dict] | None = None,
    ) -> bool:
        """원주문 잔량을 '취소한 뒤' 남은 수량을 재주문합니다.

        호출 전에 원주문의 미체결 잔량이 취소(또는 전량 체결)되어 있어야 한다
        (_settle_sell_remainder 가 보장). 재주문 수량은 매번 계좌 실보유에서
        다른 전략 몫을 뺀 값으로 상한을 둬 과매도를 막는다. 체결 상태를 모르거나
        잔량 취소에 실패하면 이중 주문 위험이 있으므로 재주문하지 않고 True 로 넘긴다.
        전체 소요 시간은 SELL_RETRY_BUDGET_SEC 로 제한한다.

        Returns:
            True = 청산 미완료(잔량이 남았거나 상태 불명), False = 완전 청산
        """
        if remaining_qty <= 0:
            return False

        stock_code = config.stock_code
        stock_name = config.stock_name

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 매도 주문 차단")
            self.last_sell_error = "일일 손실한도 도달로 전체 매매가 중지되었습니다."
            return False

        if self._is_kill_switch_active():
            print(f"[{stock_name}] 전역 킬스위치 활성화 — 신규 매수 주문 차단")
            return False

        if self._is_daily_loss_halt_active():
            print(f"[{stock_name}] 일일 손실한도 도달(전체 매매 중지 옵션) — 신규 매수 주문 차단")
            return False
        current_remaining = remaining_qty
        deadline = time.monotonic() + SELL_RETRY_BUDGET_SEC

        def give_up(msg: str) -> bool:
            order_log(f"[재주문중단] {stock_name}({stock_code}) {msg}")
            telegram_notifier.notify_failure_async(
                "분할매도재주문", stock_name, stock_code, msg, self.user, config, tz.now()
            )
            return True

        for retry_count in range(1, MAX_SELL_RETRY + 1):
            if retry_count > 1:
                if time.monotonic() + SELL_RETRY_INTERVAL_SEC > deadline:
                    return give_up(f"시간 예산 초과 — {current_remaining}주 미청산")
                time.sleep(SELL_RETRY_INTERVAL_SEC)

            # 과매도 방지: 계좌 실보유(다른 전략 몫 제외)를 매번 다시 읽는다
            sellable = self._sellable_qty(config)
            if sellable is None:
                return give_up(f"계좌 조회 실패 — 재주문 보류({current_remaining}주 미청산)")
            qty = min(current_remaining, sellable)
            if qty <= 0:
                order_log(f"[재주문불필요] {stock_name}({stock_code}) 계좌에 매도할 잔량 없음")
                return False

            order_log(
                f"[재주문시도{retry_count}] {stock_name}({stock_code})"
                f" {qty}주 매도 (사유: {reason})"
            )
            result = KIS.MakeSellMarketOrder(stock_code, qty, self._credential_for(config))
            if result is None:
                err_msg = _pop_order_error("sell")
                order_log(
                    f"[재주문실패] {stock_name}({stock_code}) {qty}주"
                    f" 재시도{retry_count}/{MAX_SELL_RETRY} — {err_msg or '사유 미상'}"
                )
                continue

            order_no = result.get("OrderNum2", "")
            retry_entry = TradeEntry.objects.create(
                user            = self.user,
                trading_config  = config,
                stock_code      = stock_code,
                stock_name      = stock_name,
                trade_type      = "SELL",
                entry_type      = entry_type,
                order_no        = order_no,
                order_quantity  = qty,
                order_price     = Decimal(str(current_price)),
                filled_quantity = 0,
                filled_price    = Decimal("0"),
                filled_amount   = Decimal("0"),
                status          = "SUBMITTED",
                note            = f"{reason} [재주문 {retry_count}/{MAX_SELL_RETRY}]",
                ordered_at      = tz.now(),
            )

            fill = self._apply_fill_to_entry(config, retry_entry, order_no, qty)
            if fill is None:
                # 체결 상태 불명 — 살아 있는 주문이 있을 수 있어 추가 주문 금지
                return give_up(f"재주문 {order_no} 체결 확인 불가 — 추가 주문 보류")

            if fill["remain_qty"] > 0:
                fill, resolved = self._cancel_remainder(config, retry_entry, fill, qty)
                if not resolved:
                    effective_avg = avg_price or self.get_average_price(config)
                    self._record_sell_entry_profit_loss(retry_entry, fill, effective_avg)
                    if retry_fills is not None:
                        retry_fills.append(fill)
                    return give_up(f"재주문 {order_no} 잔량 취소 실패 — 추가 주문 보류")

            effective_avg = avg_price or self.get_average_price(config)
            self._record_sell_entry_profit_loss(retry_entry, fill, effective_avg)
            if retry_fills is not None:
                retry_fills.append(fill)

            current_remaining -= fill["filled_qty"]
            if current_remaining <= 0:
                order_log(
                    f"[재주문성공] {stock_name}({stock_code}) 재시도{retry_count}에서 청산 완료"
                )
                return False

        return give_up(f"재시도 한도({MAX_SELL_RETRY}회) 도달 — {current_remaining}주 미청산")

    def _refetch_and_apply_fill(self, config: TradingConfig, entry: TradeEntry) -> bool:
        """KIS API로 주문 체결을 재조회하여 TradeEntry를 보정한다.

        Args:
            config: TradingConfig 인스턴스
            entry: TradeEntry 인스턴스 (filled_quantity < order_quantity)

        Returns:
            갱신 성공 시 True, 그 외 False.
        """
        # GetOrderFill 은 order_date 를 안 넘기면 조회 범위를 '오늘'로 고정한다.
        # 사후 보정은 며칠 지난 주문도 대상이므로 주문일을 명시해야 한다.
        order_date = tz.localtime(entry.created_at).strftime("%Y%m%d")
        try:
            fill = KIS.GetOrderFill(
                entry.order_no,
                self._credential_for(config),
                stock_code=entry.stock_code,
                order_date=order_date,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[{config.stock_name}] 체결 재조회 실패: {e}")
            return False

        if fill is None or fill["filled_qty"] <= entry.filled_quantity:
            return False

        old_qty = entry.filled_quantity
        cost_per_share = self._sell_cost_per_share(entry)
        entry.filled_quantity = fill["filled_qty"]
        entry.filled_price = Decimal(str(fill["avg_price"] or entry.filled_price))
        entry.filled_amount = Decimal(
            str(fill["filled_amount"] or float(entry.filled_price) * fill["filled_qty"])
        )
        entry.note = (f"{entry.note} " if entry.note else "") + (
            f"[재조회 보정: {old_qty}→{fill['filled_qty']}주]"
        )
        update_fields = ["filled_quantity", "filled_price", "filled_amount", "note"]
        # 매도 손익도 보정된 수량 기준으로 다시 계산한다 — 안 그러면 최초 조회
        # 시점의 부분체결 수량(예: 2주)으로 계산된 손익이 그대로 남는다.
        if cost_per_share:
            cost = cost_per_share * entry.filled_quantity
            profit_loss = float(entry.filled_amount) - cost
            entry.profit_loss = Decimal(str(round(profit_loss, 2)))
            entry.profit_loss_percent = profit_loss / cost * 100.0
            update_fields += ["profit_loss", "profit_loss_percent"]
        entry.save(update_fields=update_fields)
        order_log(
            f"[체결보정] {config.stock_name}({config.stock_code}) 주문 {entry.order_no}"
            f" {old_qty}→{fill['filled_qty']}주"
        )
        return True

    @staticmethod
    def _sell_cost_per_share(entry: TradeEntry) -> float | None:
        """기록된 매도 손익에서 주당 매입원가(당시 평단)를 역산한다. 산출 불가면 None.

        매도 시점의 평단을 따로 저장하지 않으므로 (체결금액 - 손익) / 체결수량 으로 복원한다.
        """
        if entry.trade_type != "SELL" or entry.profit_loss is None or not entry.filled_quantity:
            return None
        cost = float(entry.filled_amount or 0) - float(entry.profit_loss)
        return cost / entry.filled_quantity if cost > 0 else None

    def _reconcile_partial_fills(self, config: TradingConfig) -> None:
        """계좌엔 이미 없는데(잔고 0) 장부는 부분체결로 남아 순보유가 있는 경우,
        해당 매도 주문을 다시 조회해 최종 체결값으로 장부를 보정한다.

        시장가 매도가 체결 확인 재시도 시간(FILL_CONFIRM_RETRIES) 안에 완료되지
        못하면 '부분체결'로 기록된 채 방치되는데, 거래소에서는 그 뒤로도 계속
        체결이 진행돼 결국 전량 체결되는 사례가 있었다(강제청산 시간대 등).
        그 경우 이 재조회 없이 비활성화만 하면 매도 수량·손익이 장부에서
        영구적으로 누락된다.
        """
        pos = self._config_net_position(config)
        if pos.qty <= 0:
            return

        # filled_quantity < order_quantity 비교는 파이썬에서 직접 거른다
        # (DB 필드끼리 비교하려면 F() 식이 필요한데, 건수가 적어 굳이 안 씀)
        incomplete_sells = [
            e for e in TradeEntry.objects.filter(
                user=self.user, trading_config=config,
                trade_type="SELL", status="FILLED",
            ).order_by("-created_at")
            if e.filled_quantity < e.order_quantity
        ]

        for entry in incomplete_sells:
            self._refetch_and_apply_fill(config, entry)

        remain = self._config_net_position(config).qty
        if remain > 0:
            order_log(
                f"[장부불일치] {config.stock_name}({config.stock_code}) 재조회 후에도"
                f" 장부상 {remain}주가 남아 있는데 계좌 잔고는 0입니다 — 수동 확인 필요"
            )

    def _reconcile_pending_fills(self) -> None:
        """부분체결로 남아 있는 BUY 및 SELL TradeEntry를 재조회해 최종 체결값으로 보정한다.

        주문 접수 후 재시도 시간 안에 완전 체결을 확인 못한 경우, filled_quantity가
        그 시점의 부분체결 수량으로 영구 고정돼 실계좌와 DB 수량이 어긋나는 문제를 방지한다.

        대상: status="FILLED"이면서 filled_quantity < order_quantity인 항목 중
        - 방금 막 생성된 것(<1분)과 경합하지 않도록 최소 1분 이상 경과한 것만
        - 주문조회 API 보관 기간(약 7일)을 넘는 주문은 무한정 재조회하지 않음
        """
        now = tz.now()
        min_age = timedelta(minutes=1)
        max_age = timedelta(days=7)

        # 1분 이상 경과하고 7일 이내인 부분체결 항목
        cutoff_time = now - max_age
        min_time = now - min_age

        incomplete_entries = [
            e for e in TradeEntry.objects.filter(
                user=self.user,
                trade_type__in=["BUY", "SELL"],
                status="FILLED",
                created_at__lt=min_time,
                created_at__gte=cutoff_time,
            ).order_by("-created_at")
            if e.filled_quantity < e.order_quantity
        ]

        if not incomplete_entries:
            return

        print(f"[TradingEngine] 부분체결 주문 재조회: {len(incomplete_entries)}건")

        for entry in incomplete_entries:
            try:
                config = entry.trading_config
                if config is None or not config.is_active:
                    continue

                updated = self._refetch_and_apply_fill(config, entry)
                if not updated:
                    # 재조회 결과가 없거나 증가분이 없으면 기간 만료로 표시
                    if "[재조회 포기" not in (entry.note or ""):
                        entry.note = (f"{entry.note} " if entry.note else "") + (
                            "[재조회 포기: 기간 만료]"
                        )
                        entry.save(update_fields=["note"])
                elif entry.trade_type == "SELL":
                    # 매도 체결량 증가 시 순보유 수량 확인 후 전량 청산 완료 시 비활성화
                    net_qty = self._config_net_position(config).qty
                    if net_qty <= 0:
                        self._deactivate_config(config)

            except Exception as e:  # noqa: BLE001
                print(f"[TradingEngine] 부분체결 보정 오류 (무시): {e}")

    # 하위 호환성 유지용 별칭
    _reconcile_pending_buy_fills = _reconcile_pending_fills

    def _warn_orphan_positions(self, held_codes_by_account: dict[str, set]) -> None:
        """계좌엔 남아 있는데 설정이 비활성인 '고아 포지션'을 경고한다.

        _reconcile_positions 는 활성 설정만 훑으므로 반대 방향 — 매수 체결 기록이
        유실돼 미진입 후보로 정리됐거나, 계좌 조회 실패로 청산된 것처럼 처리된
        종목 — 은 아무 흔적 없이 방치된다. 실제로 며칠간 손절·강제청산이 한 번도
        돌지 않은 사례가 있어, 최소한 사이클마다 눈에 띄게 남긴다.

        상태를 바꾸지는 않는다. 복구는 /trading-status/reconcile-positions 가 한다.
        """
        inactive = TradingConfig.objects.filter(user=self.user, is_active=False)
        active_positions = set(
            TradingConfig.objects.filter(user=self.user, is_active=True).values_list(
                "stock_code", "strategy_type"
            )
        )
        for config in list(inactive):
            # 같은 종목·전략을 이어받은 새 config가 이미 활성화돼 포지션을 추적
            # 중이면(예: 재진입, 유령 포지션 복구) 이 config는 완결된 과거 이력일
            # 뿐이므로 고아 포지션이 아니다.
            if (config.stock_code, config.strategy_type) in active_positions:
                continue

            try:
                account_key = self._credential_for(config).token_cache_key
            except KisCredentialError:
                continue

            held_codes = held_codes_by_account.get(account_key)
            if held_codes is None:
                continue  # 조회 못한 계좌는 판단하지 않는다

            if config.stock_code in held_codes:
                order_log(
                    f"[고아포지션] {config.stock_name}({config.stock_code})"
                    f" 전략={config.strategy_type} — 계좌엔 보유 중인데 설정이 비활성이라"
                    f" 손절·강제청산이 돌지 않습니다. 포지션 복구가 필요합니다."
                )

    def _load_account_snapshots(self) -> tuple[dict[str, dict], dict[str, list[dict]]]:
        """활성 전략들이 사용하는 계좌마다 잔고·보유종목을 1회씩 조회합니다.

        같은 계좌를 여러 전략이 공유하면 호출도 한 번만 이루어집니다.

        Returns:
            (계좌키 → 잔고, 계좌키 → 보유종목 목록)
            잔고 조회에 실패했거나 총평가금액이 0 이하인 계좌는 잔고 dict에서 빠집니다.
        """
        balances: dict[str, dict] = {}
        holdings: dict[str, list[dict]] = {}

        for account in get_active_accounts(self.user):
            try:
                credential = credential_for_account(account)
            except KisCredentialError as e:
                print(f"[TradingEngine] 계좌 '{account.name}' 자격증명 오류: {e}")
                continue

            key = credential.token_cache_key

            try:
                balance = KIS.GetBalance(credential)
                _record_snapshot_recovery(key, "잔고조회 실패", account.name)
                if float(balance["TotalMoney"]) <= 0:
                    print(f"[TradingEngine] 계좌 '{account.name}' 잔고 부족 — 건너뜀")
                    continue
                balances[key] = balance
                print(
                    f"[TradingEngine] 계좌 '{account.name}' 잔고:"
                    f" 총={balance['TotalMoney']:,.0f}원,"
                    f" 현금={balance['RemainMoney']:,.0f}원"
                )
            except Exception as e:
                msg = f"계좌 '{account.name}' 잔고 조회 실패: {e}"
                print(f"[TradingEngine] {msg}")
                _record_snapshot_failure(key, "잔고조회 실패", msg)
                continue

            try:
                holdings[key] = KIS.GetMyStockList(credential)
                _record_snapshot_recovery(key, "보유종목 조회 실패", account.name)
            except Exception as e:
                msg = f"계좌 '{account.name}' 보유 종목 조회 실패: {e}"
                print(f"[TradingEngine] {msg} — 포지션 재조정 건너뜀")
                _record_snapshot_failure(key, "보유종목 조회 실패", msg)

        return balances, holdings

    def run_trading_cycle(self):
        """
        1회 트레이딩 사이클을 실행합니다.
        APScheduler 또는 crontab 에서 분당 1회 호출합니다.
        """
        print(f"\n[TradingEngine] === 사이클 시작 ({datetime.now()}) ===")

        if not self.is_market_open():
            print("[TradingEngine] 장 시간 아님 — 종료")
            return

        # 사이클 레벨 캐시: 계좌마다 GetBalance, GetMyStockList 각 1회만 호출
        balances, holdings_by_account = self._load_account_snapshots()
        # 신규 진입 게이트의 '당일 실현손실 % 한도'가 계좌 확정원금을 참조한다
        self._cycle_balances = balances
        self._cycle_holdings = holdings_by_account
        self._cycle_prices = {}
        if not balances:
            print("[TradingEngine] 사용 가능한 계좌 잔고 없음 — 종료")
            return

        if self._is_daily_loss_halt_active():
            print("[TradingEngine] 일일 손실한도 도달(전체 매매 중지 옵션) — 사이클 전체 중지")
            return

        # 실시간 가용 현금 추적용 — calculate_position_size는 ConfirmedCapital
        # (예수금+보유주식 매수원가)을 기준으로 계산하므로 매수해도 거의 줄지 않는다.
        # 사이클 내 여러 종목을 연달아 매수할 때 이미 쓴 금액을 반영하기 위해
        # RemainMoney를 계좌별로 차감하며 추적한다.
        available_cash = {
            key: float(balance["RemainMoney"]) for key, balance in balances.items()
        }

        # 실제 계좌 vs DB 포지션 대조 — 엔진 밖 매도 등으로 생긴 불일치 정리
        # 조회에 실패했거나 보유 종목이 없는 계좌는 재조정 대상에서 제외한다.
        # 빈 목록으로 재조정하면 모든 보유 종목을 잘못 비활성화할 위험이 있다.
        reconcilable = {k: v for k, v in holdings_by_account.items() if v}
        if reconcilable:
            try:
                self._reconcile_positions(reconcilable)
            except Exception as e:
                print(f"[TradingEngine] 포지션 재조정 실패 (무시): {e}")

        # 부분체결로 고정된 주문(BUY/SELL) 사후 보정
        try:
            self._reconcile_pending_fills()
        except Exception as e:
            print(f"[TradingEngine] 부분체결 보정 실패 (무시): {e}")

        # 설정 다시 로드 (재조정 이후 최신 상태 반영)
        self._load_configs()

        print(f"[TradingEngine] 대상 종목 수: {len(self.trading_configs)}")

        self._run_backfills()
        self._sync_trailing_stop_peaks()

        for config in self.trading_configs:
            try:
                print(f"\n[{config.stock_name}] 매매 체크 시작")

                # 이 전략이 쓰는 계좌의 사이클 캐시를 선택한다
                try:
                    account_key = self._credential_for(config).token_cache_key
                except KisCredentialError as e:
                    print(f"[{config.stock_name}] 계좌 미설정 — 건너뜀: {e}")
                    continue

                balance = balances.get(account_key)
                if balance is None:
                    print(f"[{config.stock_name}] 계좌 잔고 조회 실패 — 건너뜀")
                    continue

                # 종목 레벨 캐시: GetCurrentPrice 1회 호출 후 재사용
                try:
                    if config.stock_code in self._cycle_prices:
                        current_price = self._cycle_prices[config.stock_code]
                    else:
                        current_price = float(
                            KIS.GetCurrentPrice(config.stock_code, self._credential_for(config))
                        )
                        self._cycle_prices[config.stock_code] = current_price
                except Exception as e:
                    self._handle_price_fetch_failure(config, e)
                    continue
                account_info = self._extract_holding_info(
                    config.stock_code, holdings_by_account.get(account_key) or []
                )
                # 같은 종목이 다른 전략에도 편입돼 있으면 계좌 수량이 합산돼 오므로,
                # 이 전략의 장부 순보유로 잘라 낸 값을 사이클 전체에서 사용한다.
                holding_info = self._resolve_holding_info(config, account_info)

                # D-1 완성 분봉 수집 (현재 분은 미완성이므로 1분 전 봉 저장)
                self._collect_prev_minute_bar(config.stock_code)

                # 0. 보유 중인 포지션의 최고수익률 / 최대낙폭 실시간 업데이트
                self._update_peak_stats(config, current_price, holding_info)

                # 1. 청산 조건 체크 (우선 — 손절/트레일링스탑/전량 익절)
                should_exit, exit_reason = self.check_exit_conditions(
                    config, current_price, holding_info
                )
                if should_exit:
                    self.execute_sell_order(config, exit_reason, current_price, holding_info)
                    continue

                # 1-b. 분할 익절 체크
                stage, sell_pct, stage_reason = self.check_staged_exit(config, current_price)
                if stage is not None:
                    if sell_pct >= 100:
                        sell_ok = self.execute_sell_order(
                            config, stage_reason, current_price, holding_info
                        )
                    else:
                        sell_ok = self.execute_partial_sell_order(
                            config, sell_pct, stage_reason, current_price, holding_info
                        )
                    # 매도가 성공한 경우에만 단계 완료 기록 (순서 주의: sell 후 mark)
                    if sell_ok:
                        self._mark_staged_exit_stage(config, stage)
                    continue

                # 2. 진입 조건 체크
                should_enter = self.check_entry_conditions(config, current_price, holding_info)
                if should_enter:
                    position_amount = self.calculate_position_size(config, balance, current_price)
                    if position_amount > 0:
                        entry_amount = self.get_current_entry_amount(config, position_amount)
                        if entry_amount > 0:
                            account_cash = available_cash.get(account_key, 0.0)
                            if entry_amount > account_cash:
                                print(
                                    f"[{config.stock_name}] 가용 현금 부족 — 필요="
                                    f"{entry_amount:,.0f}원, 가용={account_cash:,.0f}원"
                                    " — 매수 스킵"
                                )
                            elif self.execute_buy_order(config, entry_amount, current_price):
                                available_cash[account_key] = account_cash - entry_amount
                                self._mark_theme_signal_executed(config)
                        else:
                            print(f"[{config.stock_name}] 피라미딩 한도 초과")

            except Exception as e:
                print(f"[{config.stock_name}] 처리 오류: {e}")
                traceback.print_exc()

        print(f"[TradingEngine] === 사이클 완료 ({datetime.now()}) ===\n")
