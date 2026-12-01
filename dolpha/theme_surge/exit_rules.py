"""급등테마주 전용 청산 규칙 — 데이 트레이딩 기준.

Manual 기본값(손절 8% / 트레일링 트리거 8%)은 주 단위 스윙에 맞춰진 값이라
1분봉 눌림목·돌파로 진입하는 이 전략과 시간축이 맞지 않는다. 그래서 청산도
진입 신호가 만들어 낸 좌표(눌림 저점, 돌파가)를 그대로 기준으로 삼는다.

    T (1T) = 돌파가 - 눌림 저점        ← 진입 신호가 만든 측정 상승폭
    손절가 = 눌림 저점                  ← 진입 근거가 깨지는 지점
    목표가 = 평단 + n × T              ← n 은 유저가 차수별로 설정

손절폭이 곧 1T 근처이므로 nT 는 사실상 nR 이 되고, 배팅 사이즈를
"손절 시 계좌의 X%" 로 잡으면 손익비 계산이 그대로 성립한다.

이 모듈은 DB 조회와 순수 판정만 담당하고, 주문 실행은 TradingEngine 이 한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as date_cls, datetime, time as time_cls, timedelta

from .config import (
    DEFAULT_EXIT_STAGES,
    DEFAULT_FORCE_EXIT_TIME,
    DEFAULT_MAX_LOSS_PCT,
    DEFAULT_MAX_POSITION_PCT,
    DEFAULT_OVERNIGHT_BREAKEVEN_STOP,
    DEFAULT_OVERNIGHT_ENABLED,
    DEFAULT_OVERNIGHT_MAX_DAYS,
    DEFAULT_OVERNIGHT_MIN_COUNT,
    DEFAULT_OVERNIGHT_MIN_PROFIT_R,
    DEFAULT_TRAILING_BAR_COUNT,
    DEFAULT_TRAILING_BAR_UNIT,
    DEFAULT_TRAILING_START_T,
    FORCE_EXIT_PROFIT_GRACE_MIN,
    FORCE_EXIT_PROFIT_GRACE_T,
    PULLBACK_MAX_PCT,
    TRAILING_BAR_UNIT_MINUTES,
)
from .overnight import normalize_conditions


@dataclass(frozen=True)
class ExitSettings:
    """유저의 급등테마주 청산 설정 스냅샷 (TradingDefaults 에서 읽어 정규화)."""

    use_own_exit: bool
    max_loss_pct: float
    max_position_pct: float                   # 1종목 최대 비중(계좌 대비 %)
    stages: tuple[tuple[float, float], ...]   # ((T배수, 청산비율%), ...) T 오름차순
    use_trailing: bool
    trailing_start_t: float
    trailing_bar_unit: str
    trailing_bar_count: int
    force_exit_enabled: bool
    force_exit_time: time_cls
    # 오버나이트 보유 — 강제청산 시각의 수급 조건 충족 시 익일로 이월
    overnight_enabled: bool
    overnight_conditions: tuple[str, ...]     # 평가할 조건 키 (foreign/institution/program/shinhan_top5)
    overnight_min_count: int                  # 이월에 필요한 충족 개수
    overnight_max_days: int                   # 이 보유 거래일차에 도달하면 조건 무관 강제청산
    overnight_min_profit_r: float = DEFAULT_OVERNIGHT_MIN_PROFIT_R  # 평가손익 ≥ 이 R 일 때만 이월
    overnight_breakeven_stop: bool = DEFAULT_OVERNIGHT_BREAKEVEN_STOP  # 이월 확정 시 손절가 → 평단


@dataclass(frozen=True)
class ExitDecision:
    """청산 판정 결과.

    sell_pct 가 100 이면 전량, 그 미만이면 부분 매도.
    stage 는 분할 익절 차수(1부터). 전량 청산 사유면 None.
    """

    should_exit: bool
    sell_pct: float = 0.0
    reason: str = ""
    stage: int | None = None


@dataclass
class PositionState:
    """급등테마주 포지션의 현재 상태 스냅샷."""

    avg_price: float
    current_price: float = 0.0
    stop_price: float | None = None
    t_value: float | None = None
    peak_price: float | None = None
    completed_stages: list[int] | None = None
    completed_exit_stages: int = 0
    trailing_started: bool = False
    trailing_line: float | None = None
    days_held: int = 1
    overnight_hold: bool = False
    stop_label: str = "눌림저점"
    initial_entry_price: float = 0.0

    @property
    def base_entry_price(self) -> float:
        """분할 익절 및 트레일링 스탑 기준가 (1차 진입가 우선, 미지정 시 평단가)."""
        return self.initial_entry_price if self.initial_entry_price > 0 else self.avg_price



# ──────────────────────────────────────────────────────────────
# 설정 읽기
# ──────────────────────────────────────────────────────────────

def normalize_stages(raw: object) -> tuple[tuple[float, float], ...]:
    """설정에 저장된 분할 익절 차수를 (T배수, 청산비율) 튜플로 정규화한다.

    잘못된 항목(숫자 아님, 0 이하, 비율 범위 밖)은 조용히 버리지 않고 제외한 뒤
    남은 것만 T 오름차순으로 정렬한다. 전부 버려지면 빈 튜플을 반환하고,
    호출부는 분할 익절 없이 트레일링/손절만으로 운용한다.
    """
    if not isinstance(raw, (list, tuple)):
        return ()

    cleaned: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            t_mult = float(item.get("t"))
            raw_pct = item.get("sell_pct") if item.get("sell_pct") is not None else item.get("ratio_pct")
            sell_pct = float(raw_pct)
        except (TypeError, ValueError):
            continue
        if t_mult <= 0 or not (0 < sell_pct <= 100):
            continue
        cleaned.append((t_mult, sell_pct))

    return tuple(sorted(cleaned, key=lambda pair: pair[0]))


def _float_or(value, fallback: float) -> float:
    """None·형식 오류만 기본값으로 대체한다 (0·음수는 유효한 설정값)."""
    try:
        return float(value) if value is not None else fallback
    except (TypeError, ValueError):
        return fallback


def load_exit_settings(defaults, account_mode: str | None = None) -> ExitSettings:
    """TradingDefaults 에서 급등테마주 청산 설정을 읽는다.

    설정 객체가 없거나 필드가 비어 있으면 config.py 기본값으로 대체한다.
    실계좌(account_mode == "REAL")일 때는 안전을 위해 오버나이트를 비활성화(당일청산)한다.
    """
    is_real = account_mode == "REAL"
    if defaults is None:
        stages = normalize_stages(DEFAULT_EXIT_STAGES)
        return ExitSettings(
            use_own_exit=True,
            max_loss_pct=DEFAULT_MAX_LOSS_PCT,
            max_position_pct=DEFAULT_MAX_POSITION_PCT,
            stages=stages,
            use_trailing=True,
            trailing_start_t=DEFAULT_TRAILING_START_T,
            trailing_bar_unit=DEFAULT_TRAILING_BAR_UNIT,
            trailing_bar_count=DEFAULT_TRAILING_BAR_COUNT,
            force_exit_enabled=True,
            force_exit_time=DEFAULT_FORCE_EXIT_TIME,
            overnight_enabled=False if is_real else DEFAULT_OVERNIGHT_ENABLED,
            overnight_conditions=tuple(normalize_conditions(None)),
            overnight_min_count=DEFAULT_OVERNIGHT_MIN_COUNT,
            overnight_max_days=DEFAULT_OVERNIGHT_MAX_DAYS,
        )

    stages = normalize_stages(getattr(defaults, "theme_surge_exit_stages", None))
    overnight_conditions = tuple(
        normalize_conditions(getattr(defaults, "theme_surge_overnight_conditions", None))
    )
    unit = getattr(defaults, "theme_surge_trailing_bar_unit", None)
    if unit not in TRAILING_BAR_UNIT_MINUTES:
        unit = DEFAULT_TRAILING_BAR_UNIT

    return ExitSettings(
        use_own_exit=bool(getattr(defaults, "theme_surge_use_own_exit", True)),
        max_loss_pct=float(
            getattr(defaults, "theme_surge_max_loss", None) or DEFAULT_MAX_LOSS_PCT
        ),
        max_position_pct=float(
            getattr(defaults, "theme_surge_max_position_pct", None)
            or DEFAULT_MAX_POSITION_PCT
        ),
        stages=stages,
        use_trailing=bool(getattr(defaults, "theme_surge_use_trailing", True)),
        trailing_start_t=float(
            getattr(defaults, "theme_surge_trailing_start_t", None)
            or DEFAULT_TRAILING_START_T
        ),
        trailing_bar_unit=unit,
        trailing_bar_count=max(
            1, int(getattr(defaults, "theme_surge_trailing_bar_count", None) or DEFAULT_TRAILING_BAR_COUNT)
        ),
        force_exit_enabled=bool(getattr(defaults, "theme_surge_force_exit_enabled", True)),
        force_exit_time=getattr(defaults, "theme_surge_force_exit_time", None)
        or DEFAULT_FORCE_EXIT_TIME,
        overnight_enabled=(
            False
            if is_real
            else bool(
                getattr(defaults, "theme_surge_overnight_enabled", DEFAULT_OVERNIGHT_ENABLED)
            )
        ),
        overnight_conditions=overnight_conditions,
        overnight_min_count=max(
            1,
            min(
                int(
                    getattr(defaults, "theme_surge_overnight_min_count", None)
                    or DEFAULT_OVERNIGHT_MIN_COUNT
                ),
                len(overnight_conditions),
            ),
        ),
        overnight_max_days=max(
            1,
            int(
                getattr(defaults, "theme_surge_overnight_max_days", None)
                or DEFAULT_OVERNIGHT_MAX_DAYS
            ),
        ),
        overnight_min_profit_r=_float_or(
            getattr(defaults, "theme_surge_overnight_min_profit_r", None),
            DEFAULT_OVERNIGHT_MIN_PROFIT_R,
        ),
        overnight_breakeven_stop=bool(
            getattr(defaults, "theme_surge_overnight_breakeven_stop", DEFAULT_OVERNIGHT_BREAKEVEN_STOP)
        ),
    )


# ──────────────────────────────────────────────────────────────
# 진입 시점 좌표 확정
# ──────────────────────────────────────────────────────────────

def derive_entry_levels(
    pullback_low: float | None, breakout_price: float, entry_price: float
) -> tuple[float, float] | None:
    """진입 신호에서 손절가와 1T 폭을 뽑는다.

    Args:
        pullback_low:   진입 신호의 눌림 저점 (손절가)
        breakout_price: 돌파 판정에 쓴 가격
        entry_price:    실제 진입 가격 (fallback 계산 기준)

    Returns:
        (손절가, 1T 폭). 계산 불가 시 None.
    """
    if entry_price <= 0:
        return None

    low = pullback_low or 0.0
    if low <= 0 or low >= breakout_price:
        # 눌림 저점을 복원하지 못한 경우: 눌림목 최대 깊이를 손절폭으로 쓰는 보수적 대체
        low = entry_price * (1 - PULLBACK_MAX_PCT / 100.0)

    t_value = breakout_price - low
    if t_value <= 0:
        t_value = entry_price - low
    if t_value <= 0:
        return None

    return low, t_value


def stop_loss_pct(entry_price: float, stop_price: float) -> float | None:
    """손절가를 진입가 대비 하락률(%)로 환산한다. 포지션 사이징에 쓴다."""
    if entry_price <= 0 or stop_price <= 0 or stop_price >= entry_price:
        return None
    return (entry_price - stop_price) / entry_price * 100.0


# ──────────────────────────────────────────────────────────────
# 청산 판정
# ──────────────────────────────────────────────────────────────

def next_stage(
    settings: ExitSettings,
    completed_stages: list[int],
    avg_price: float,
    t_value: float,
    current_price: float,
    initial_entry_price: float = 0.0,
) -> tuple[int, float, float] | None:
    """도달했지만 아직 실행하지 않은 분할 익절 차수 중 가장 높은 차수를 찾는다.

    급등 구간에서 1분 사이에 2차·3차를 한꺼번에 통과할 수 있으므로,
    가장 높은 도달 차수를 골라 그 아래 차수는 함께 완료 처리한다.
    피라미딩(추가 매수)으로 avg_price 가 올라가더라도 분할 익절 목표가는
    1차 진입가(initial_entry_price)를 기준점으로 고정한다.

    Returns:
        (최고 도달 차수, 누적 청산 비율%, 최고 차수 목표가). 도달한 차수가 없으면 None.
        건너뛴 하위 차수의 청산 비율도 합산해 반환하므로, 호출부는 이 하나의
        매도로 (하위 차수 포함) 도달분을 한 번에 처리하면 된다.
    """
    base_price = initial_entry_price if initial_entry_price > 0 else avg_price
    if not settings.stages or t_value <= 0 or base_price <= 0:
        return None

    top_index: int | None = None
    top_target = 0.0
    cumulative_pct = 0.0
    for index, (t_mult, sell_pct) in enumerate(settings.stages, start=1):
        target = base_price + t_value * t_mult
        if current_price >= target and index not in completed_stages:
            top_index = index
            top_target = target
            cumulative_pct += sell_pct

    if top_index is None:
        return None
    return top_index, cumulative_pct, top_target


def check_staged_profit(
    position: PositionState,
    settings: ExitSettings,
    current_price: float | None = None,
) -> ExitDecision | None:
    """PositionState 의 1차 진입가(base_entry_price) 기준으로 분할 익절 시그널을 판정한다."""
    price = current_price if current_price is not None else position.current_price
    base_price = position.base_entry_price
    t_value = position.t_value or 0.0
    if t_value <= 0 or base_price <= 0 or price <= 0:
        return None

    if position.completed_stages is not None:
        completed = list(position.completed_stages)
    else:
        completed = list(range(1, position.completed_exit_stages + 1))

    stage = next_stage(
        settings,
        completed,
        position.avg_price,
        t_value,
        price,
        initial_entry_price=base_price,
    )
    if stage is None:
        return None

    index, sell_pct, target = stage
    t_mult = settings.stages[index - 1][0]
    return ExitDecision(
        True,
        sell_pct,
        f"{index}차 익절({t_mult:g}T={target:,.0f} 도달, 기준가 {base_price:,.0f}, {sell_pct:g}%)",
        stage=index,
    )


def trailing_stop_line(
    settings: ExitSettings, bars: list[dict], exclude_last: int = 1
) -> float | None:
    """직전 N봉의 최저가를 트레일링 스탑 라인으로 계산한다.

    현재 진행 중인 봉은 아직 저가가 확정되지 않았으므로 기본적으로 제외한다.
    (제외하지 않으면 자기 자신의 저가에 걸려 즉시 청산되는 자기참조가 생긴다.)
    """
    if not bars:
        return None

    closed = bars[: len(bars) - exclude_last] if exclude_last else bars
    window = closed[-settings.trailing_bar_count :]
    if not window:
        return None

    lows = [bar["low"] for bar in window if bar.get("low")]
    return min(lows) if lows else None


def evaluate_exit(
    settings: ExitSettings,
    *,
    avg_price: float = 0.0,
    current_price: float = 0.0,
    stop_price: float | None = None,
    t_value: float | None = None,
    peak_price: float | None = None,
    completed_stages: list[int] | None = None,
    trailing_started: bool = False,
    trailing_line: float | None = None,
    now: datetime | None = None,
    days_held: int = 1,
    overnight_hold: bool = False,
    stop_label: str = "눌림저점",
    initial_entry_price: float = 0.0,
    position: PositionState | None = None,
) -> ExitDecision:
    """급등테마주 포지션의 청산 여부를 판정한다.

    우선순위:
      1. 보유기간 만료 (오버나이트 사용 시, days_held >= overnight_max_days) → 전량
      2. 당일 강제 청산 시각 도달 (오버나이트 이월 조건 미충족 시)          → 전량
      3. 손절 (눌림 저점 이탈)                                             → 전량
      4. 분할 익절 (nT 도달, 1차 진입가 기준점 고정)                        → 차수별 비율
      5. 트레일링 스탑 (nT 초과 후 추적, 1차 진입가 기준점 고정)             → 잔량 전량

    Args:
        days_held:      첫 매수 체결일부터 오늘까지의 보유 거래일 수 (당일 진입 = 1)
        overnight_hold: 강제청산 시각에 수급 조건이 충족돼 익일 이월로 판정됐는가
        stop_label:     손절 사유에 표시할 손절가 이름 (이월 포지션의 본전 손절 등)
    """
    if position is not None:
        avg_price = avg_price or position.avg_price
        current_price = current_price or position.current_price
        stop_price = stop_price if stop_price is not None else position.stop_price
        t_value = t_value if t_value is not None else position.t_value
        peak_price = peak_price if peak_price is not None else position.peak_price
        if completed_stages is None:
            if position.completed_stages is not None:
                completed_stages = list(position.completed_stages)
            else:
                completed_stages = list(range(1, position.completed_exit_stages + 1))
        trailing_started = trailing_started or position.trailing_started
        trailing_line = trailing_line if trailing_line is not None else position.trailing_line
        if days_held == 1 and position.days_held != 1:
            days_held = position.days_held
        overnight_hold = overnight_hold or position.overnight_hold
        if stop_label == "눌림저점" and position.stop_label != "눌림저점":
            stop_label = position.stop_label
        initial_entry_price = initial_entry_price or position.initial_entry_price
    else:
        completed_stages = list(completed_stages) if completed_stages is not None else []

    position = PositionState(
        avg_price=avg_price,
        current_price=current_price,
        stop_price=stop_price,
        t_value=t_value,
        peak_price=peak_price,
        completed_stages=completed_stages,
        completed_exit_stages=len(completed_stages),
        trailing_started=trailing_started,
        trailing_line=trailing_line,
        days_held=days_held,
        overnight_hold=overnight_hold,
        stop_label=stop_label,
        initial_entry_price=initial_entry_price,
    )

    base_price = position.base_entry_price
    if avg_price <= 0 or current_price <= 0:
        return ExitDecision(False)

    if now is None:
        now = datetime.now()

    # 1·2. 강제 청산 시각 처리 — 오버나이트 갭 리스크 차단.
    if settings.force_exit_enabled and now.time() >= settings.force_exit_time:
        # 1. 보유 거래일이 상한에 도달하면 조건과 무관하게 전량 청산
        if settings.overnight_enabled and days_held >= settings.overnight_max_days:
            return ExitDecision(
                True, 100.0, f"보유기간 만료 강제청산({days_held}일차)"
            )

        # 2. 수급 조건 충족(overnight_hold) → 강제청산 건너뛰고 익일 이월.
        #    미충족이면 예정대로 청산하되, +1T 이상 수익 중이면 GRACE_MIN 분 추격 연장.
        holding_overnight = settings.overnight_enabled and overnight_hold
        if not holding_overnight:
            in_profit = (
                t_value
                and t_value > 0
                and current_price >= base_price + t_value * FORCE_EXIT_PROFIT_GRACE_T
            )
            grace_deadline = (
                datetime.combine(now.date(), settings.force_exit_time, tzinfo=now.tzinfo)
                + timedelta(minutes=FORCE_EXIT_PROFIT_GRACE_MIN)
            )
            if not (in_profit and now < grace_deadline):
                return ExitDecision(
                    True, 100.0, f"당일 강제청산({settings.force_exit_time:%H:%M})"
                )

    # 2. 손절 — 진입 근거(눌림목)가 깨진 지점
    if stop_price and current_price <= stop_price:
        loss_pct = (current_price - avg_price) / avg_price * 100.0
        return ExitDecision(True, 100.0, f"손절({stop_label} {stop_price:,.0f} 이탈, {loss_pct:+.2f}%)")

    # 3. 분할 익절 — nT 도달 (트레일링 스탑보다 먼저 평가하여 최소 1차 수익 확정 보장)
    if t_value and t_value > 0:
        staged_decision = check_staged_profit(position, settings, current_price)
        if staged_decision is not None:
            return staged_decision

    # 4. 트레일링 스탑 — nT 초과 후부터 직전 N봉 최저점 추적
    if settings.use_trailing and t_value and t_value > 0:
        trailing_activation_price = base_price + settings.trailing_start_t * t_value
        activated = trailing_started or (
            peak_price is not None and peak_price >= trailing_activation_price
        )
        if activated and trailing_line and current_price <= trailing_line:
            unit_label = TRAILING_BAR_UNIT_MINUTES[settings.trailing_bar_unit][1]
            return ExitDecision(
                True,
                100.0,
                f"트레일링스탑({unit_label} {settings.trailing_bar_count}봉 최저 "
                f"{trailing_line:,.0f} 이탈)",
            )

    return ExitDecision(False)


def is_trailing_triggered(
    settings: ExitSettings,
    avg_price: float,
    t_value: float | None,
    peak_price: float | None,
    initial_entry_price: float = 0.0,
) -> bool:
    """트레일링 추적을 시작할 수준(nT 초과)에 도달했는지 판정한다."""
    if not settings.use_trailing or not t_value or t_value <= 0:
        return False
    base_price = initial_entry_price if initial_entry_price > 0 else avg_price
    if base_price <= 0 or peak_price is None:
        return False
    return peak_price >= base_price + t_value * settings.trailing_start_t


# ──────────────────────────────────────────────────────────────
# 봉 조회 (트레일링 최저점용)
# ──────────────────────────────────────────────────────────────

def fetch_bars(stock_code: str, settings: ExitSettings, now: datetime) -> list[dict]:
    """트레일링 판정에 쓸 봉 목록을 설정된 단위로 조회한다.

    1분봉/5분봉은 엔진이 매 분 적재하는 `stock_minute_ohlcv` 를 집계해 쓰고,
    일봉은 기존 일별 OHLCV 를 쓴다.
    """
    if settings.trailing_bar_unit == "1d":
        return _fetch_daily_bars(stock_code, settings.trailing_bar_count + 1, now.date())

    minutes = TRAILING_BAR_UNIT_MINUTES[settings.trailing_bar_unit][0]
    return _fetch_minute_bars(stock_code, settings.trailing_bar_count + 1, minutes, now)


def _fetch_minute_bars(
    stock_code: str, need: int, group_minutes: int, now: datetime
) -> list[dict]:
    """당일 1분봉을 group_minutes 단위로 묶어 최근 need 개를 반환한다."""
    from myweb.models import StockMinuteOhlcv

    # 필요한 봉 수 × 단위 + 여유. 결측(거래 없는 분)을 감안해 넉넉히 조회한다.
    lookback_minutes = need * group_minutes * 3
    since = now - timedelta(minutes=lookback_minutes)

    rows = list(
        StockMinuteOhlcv.objects.filter(
            stock_code=stock_code, bar_datetime__gte=since
        )
        .order_by("bar_datetime")
        .values("bar_datetime", "open", "high", "low", "close", "volume")
    )
    if not rows:
        return []

    if group_minutes <= 1:
        return [_to_bar(row) for row in rows]

    grouped: dict[datetime, dict] = {}
    for row in rows:
        moment = row["bar_datetime"]
        bucket = moment.replace(
            minute=(moment.minute // group_minutes) * group_minutes,
            second=0,
            microsecond=0,
        )
        current = grouped.get(bucket)
        if current is None:
            grouped[bucket] = {
                "datetime": bucket,
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
                "volume": row["volume"],
            }
            continue
        current["high"] = max(current["high"], row["high"])
        current["low"] = min(current["low"], row["low"])
        current["close"] = row["close"]
        current["volume"] += row["volume"]

    return [grouped[key] for key in sorted(grouped)]


def _fetch_daily_bars(stock_code: str, need: int, today: date_cls) -> list[dict]:
    """최근 need 개 일봉을 반환한다 (거래정지일 제외)."""
    from myweb.models import StockOHLCV

    rows = list(
        StockOHLCV.objects.filter(code_id=stock_code, date__lte=today, open__gt=0)
        .order_by("-date")
        .values("date", "open", "high", "low", "close", "volume")[:need]
    )
    return [
        {
            "datetime": row["date"],
            "open": row["open"],
            "high": row["high"],
            "low": row["low"],
            "close": row["close"],
            "volume": row["volume"],
        }
        for row in reversed(rows)
    ]


def _to_bar(row: dict) -> dict:
    return {
        "datetime": row["bar_datetime"],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "volume": row["volume"],
    }
