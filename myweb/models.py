from datetime import time as dt_time

from django.db import models
from django.contrib.auth.models import AbstractUser


# Default functions for JSONField
def default_theme_surge_force_exit_time():
    """급등테마주 당일 강제 청산 기본 시각 (동시호가 직전)."""
    return dt_time(15, 20)


def default_theme_surge_entry_cutoff():
    """급등테마주 신규 진입 마감 시각 (14시 이후 진입 승률 25% 실측)."""
    return dt_time(14, 0)


def default_theme_surge_entry_stages():
    """급등테마주 분할 진입 기본 차수.

    T = 진입 신호의 눌림 저점 → 전고점 돌파가 사이의 상승폭.
    1차는 항상 t=0.0(돌파 즉시), 2차부터는 최초 체결가 + t×T 도달 시 추가 진입.
    기본값은 1차만 있으므로 기존 일괄 진입과 동일한 동작.
    """
    return [{"t": 0.0, "weight_pct": 100.0}]


def default_theme_surge_exit_stages():
    """급등테마주 분할 익절 기본 차수.

    T = 진입 신호의 눌림 저점 → 전고점 돌파가 사이의 상승폭.
    1.5T 소량 선익절 후 본체를 3T 이후로 이연해 급등 추세의 상방을 남기고,
    잔여 20% 는 트레일링 스탑이 담당한다.
    """
    return [
        {"t": 1.5, "sell_pct": 25.0},
        {"t": 3.0, "sell_pct": 35.0},
        {"t": 4.5, "sell_pct": 20.0},
    ]


def default_theme_surge_overnight_conditions():
    """급등테마주 오버나이트 이월 판정에 쓸 수급 조건 키 (기본: 4개 전부)."""
    return ["foreign", "institution", "program", "shinhan_top5"]


def default_manual_positions():
    return [100]


def default_turtle_positions():
    return [25, 25, 25, 25]


def default_turtle_pyramiding_entries():
    return ["", "", ""]


# Create your models here.
class StockIndex(models.Model):
    code = models.CharField(max_length=10, primary_key=True)  # 지수 코드
    name = models.CharField(max_length=100)  # 지수명
    market = models.CharField(max_length=50)  # 시장 (예: 'KOSPI', 'NASDAQ')

    def __str__(self):
        return self.name


class IndexOHLCV(models.Model):
    code = models.ForeignKey(
        StockIndex, on_delete=models.CASCADE, related_name="index_ohlcv"
    )  # 지수 코드 (StockIndex 모델과 연결)
    date = models.DateField()  # 날짜
    open = models.FloatField(default=0.0)  # 시가
    high = models.FloatField(default=0.0)  # 고가
    low = models.FloatField(default=0.0)  # 저가
    close = models.FloatField(default=0.0)  # 종가
    volume = models.FloatField(default=0.0)  # 거래량
    change = models.FloatField(default=0.0)  # 전일 대비 변화율

    class Meta:
        # 테이블 이름 지정 (기존 테이블과 매핑)
        db_table = "index_ohlcv"
        # 복합 기본 키 설정
        constraints = [
            models.UniqueConstraint(fields=["code", "date"], name="unique_index_date")
        ]
        # 관리자 패널에서 보기 좋게 정렬
        ordering = ["code", "date"]

    def __str__(self):
        return f"{self.code} ({self.date})"


class Company(models.Model):
    code = models.CharField(max_length=10, primary_key=True)
    indices = models.ManyToManyField(
        StockIndex, related_name="companies"
    )  # 다대다 관계
    name = models.CharField(max_length=100)
    market = models.CharField(max_length=50)
    sector = models.CharField(
        max_length=100, null=True, blank=True
    )  # 섹터 (예: 'Technology')
    industry = models.CharField(
        max_length=200, null=True, blank=True
    )  # 업종 (예: 'Software & Services')
    shares_outstanding = models.BigIntegerField(null=True, blank=True)  # 상장주식수
    # listing_date = models.DateField()
    # settle_month = models.CharField(max_length=10)
    # representative = models.CharField(max_length=100)
    # homepage = models.URLField(max_length=200)
    # region = models.CharField(max_length=50)

    def __str__(self):
        return self.name


class StockOHLCV(models.Model):
    code = models.ForeignKey(
        Company, on_delete=models.CASCADE, related_name="ohlcv"
    )  # 종목 코드 (Company 모델과 연결)
    # name = models.CharField(max_length=100)  # 종목명
    # market = models.CharField(max_length=50)  # 시장 (예: 'NASDAQ')
    date = models.DateField()  # 날짜
    open = models.FloatField(default=0.0)  # 시가
    high = models.FloatField(default=0.0)  # 고가
    low = models.FloatField(default=0.0)  # 저가
    close = models.FloatField(default=0.0)  # 종가
    volume = models.FloatField(default=0.0)  # 거래량
    change = models.FloatField(default=0.0)  # 전일 대비 변화율

    class Meta:
        # 테이블 이름 지정 (기존 테이블과 매핑)
        db_table = "stock_ohlcv"
        # 복합 기본 키 설정
        constraints = [
            models.UniqueConstraint(fields=["code", "date"], name="unique_code_date")
        ]
        # 관리자 패널에서 보기 좋게 정렬
        ordering = ["code", "date"]

    def __str__(self):
        return f"{self.code} ({self.date})"


class EtfMeta(models.Model):
    """국내 상장 ETF 메타. Company(market="ETF")와 1:1.

    분류 플래그는 dolpha.etf.classify가 FDR Category와 종목명으로 채운다.
    거래대금·괴리율은 수집 시점 직전 20거래일 평균이다.
    """

    code = models.OneToOneField(
        Company, on_delete=models.CASCADE, primary_key=True, related_name="etf_meta"
    )
    category = models.IntegerField(null=True, blank=True)  # FDR ETF/KR Category (1~7)
    underlying_key = models.CharField(max_length=100, blank=True, default="")  # 중복 지수 묶음 키
    is_leverage = models.BooleanField(default=False)
    is_inverse = models.BooleanField(default=False)
    is_bond = models.BooleanField(default=False)  # 채권·금리·머니마켓·CD·KOFR
    nav = models.FloatField(null=True, blank=True)
    avg_trading_value_20d = models.FloatField(null=True, blank=True)  # 원
    avg_premium_pct_20d = models.FloatField(null=True, blank=True)  # |종가/NAV-1| 평균(%)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "etf_meta"

    def __str__(self):
        return f"ETF {self.code_id}"


class StockAnalysis(models.Model):
    code = models.ForeignKey(
        Company, on_delete=models.CASCADE, related_name="analysis"
    )  # 종목 코드 (Company 모델과 연결)
    # name = models.CharField(max_length=100)  # 종목명
    # market = models.CharField(max_length=50)  # 시장 (예: 'NASDAQ')
    date = models.DateField()  # 날짜
    ma50 = models.FloatField(default=0.0)  # 50일 이동평균
    ma150 = models.FloatField(default=0.0)  # 240일 이동평균
    ma200 = models.FloatField(default=0.0)  # 200일 이동평균
    rsScore = models.FloatField(default=0.0)  # 상대강도지수
    rsScore1m = models.FloatField(default=0.0)  # 1개월 상대강도지수
    rsScore3m = models.FloatField(default=0.0)  # 3개월 상대강도지수
    rsScore6m = models.FloatField(default=0.0)  # 6개월 상대강도지수
    rsScore12m = models.FloatField(default=0.0)  # 12개월 상대강도지수
    rsRank = models.FloatField(default=0.0)  # 상대강도랭킹
    rsRank1m = models.FloatField(default=0.0)  # 1개월 상대강도랭킹
    rsRank3m = models.FloatField(default=0.0)  # 3개월 상대강도랭킹
    rsRank6m = models.FloatField(default=0.0)  # 6개월 상대강도랭킹
    rsRank12m = models.FloatField(default=0.0)  # 12개월 상대강도랭킹
    max_52w = models.FloatField(default=0.0)  # 52주 최고가
    min_52w = models.FloatField(default=0.0)  # 52주 최저가
    max_52w_date = models.DateField(null=True, blank=True)  # 52주 최고가 날짜
    min_52w_date = models.DateField(null=True, blank=True)  # 52주 최저가 날짜
    max_50d = models.FloatField(default=0.0)  # 50일 최고가
    min_50d = models.FloatField(default=0.0)  # 50일 최저가
    max_50d_date = models.DateField(null=True, blank=True)  # 50일 최고가 날짜
    min_50d_date = models.DateField(null=True, blank=True)  # 50일 최저가 날짜
    atr = models.FloatField(default=0.0)  # 평균 진폭 (Average True Range)
    atrRatio = models.FloatField(default=0.0)  # 평균 진폭 비율 (ATR Rate)
    is_minervini_trend = models.BooleanField(
        default=False
    )  # 미너비니 트렌드 템플릿 조건 충족 여부

    market_cap = models.BigIntegerField(null=True, blank=True)  # 시가총액 (원)

    # High Tight Flag (HTF) 패턴 관련 필드
    htf_8week_gain = models.FloatField(default=0.0)  # 8주간 최대 상승률 (%)
    htf_max_pullback = models.FloatField(default=0.0)  # 최대 조정폭 (%)
    htf_pattern_detected = models.BooleanField(default=False)  # HTF 패턴 인식 여부
    htf_pattern_start_date = models.DateField(null=True, blank=True)  # 패턴 시작일 (최저점)
    htf_pattern_peak_date = models.DateField(null=True, blank=True)  # 고점 날짜
    htf_current_status = models.CharField(
        max_length=20, 
        default='none',
        choices=[
            ('none', '해당 없음'),
            ('rising', '상승중'),
            ('pullback', '조정중'),
            ('breakout', '돌파'),
        ]
    )  # 현재 HTF 패턴 상태

    class Meta:
        # 테이블 이름 지정 (기존 테이블과 매핑)
        db_table = "stock_analysis"
        # 복합 기본 키 설정
        constraints = [
            models.UniqueConstraint(
                fields=["code", "date"], name="uniqueAnalysis_code_date"
            )
        ]
        # 관리자 패널에서 보기 좋게 정렬
        ordering = ["code", "date"]
        indexes = [
            # latest("date") 쿼리 및 날짜별 필터 최적화
            models.Index(fields=["date"], name="idx_stockanalysis_date"),
            # MTT 필터 조건 최적화 (is_minervini_trend=True, date=X)
            models.Index(
                fields=["date", "is_minervini_trend"],
                name="idx_stockanalysis_date_mtt",
            ),
            # MTT 연속 유지일 히스토리 쿼리 최적화 (code_id, date DESC)
            models.Index(
                fields=["code", "-date"],
                name="idx_sa_code_date_desc",
            ),
        ]

    def __str__(self):
        return f"{self.code} ({self.date})"


class StockFinancialStatement(models.Model):
    code = models.ForeignKey(
        Company, on_delete=models.CASCADE, related_name="financial"
    )  # 종목 코드 (Company 모델과 연결)
    # name = models.CharField(max_length=100)  # 종목명
    # market = models.CharField(max_length=50)  # 시장 (예: 'NASDAQ')
    year = models.CharField(max_length=4)  # 연도 (예: '2023', '2022')
    quarter = models.CharField(max_length=3)  # 분기 (예: 'Q1', 'Q2', 'Q3', 'Q4')
    statement_type = models.CharField(
        max_length=10
    )  # sj_nm, 재무제표 종류 (예: 재무상태표 또는 손익계산서)
    account_name = models.CharField(
        max_length=20
    )  # account_nm, 계정명 (예: 유동자산, 매출액 등)
    amount = models.BigIntegerField()  # thstrm_amount, 금액

    class Meta:
        # 테이블 이름 지정 (기존 테이블과 매핑)
        db_table = "stock_financial"
        # 복합 기본 키 설정
        constraints = [
            models.UniqueConstraint(
                fields=["code", "year", "quarter", "statement_type", "account_name"],
                name="uniqueFinancial_code_year_quarter",
            )
        ]
        # 관리자 패널에서 보기 좋게 정렬
        ordering = ["year", "quarter"]

    def __str__(self):
        return f"{self.code} ({self.year}, {self.quarter})"


# 사용자 인증 관련 모델들
class User(AbstractUser):
    google_id = models.CharField(max_length=100, unique=True, null=True, blank=True)
    profile_picture = models.URLField(null=True, blank=True)
    # 구글 로그인만으로는 서비스를 쓸 수 없다. 관리자가 승인해야 API 접근이 열린다.
    is_approved = models.BooleanField(default=False)
    approved_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "auth_user"

    def __str__(self):
        return self.username

    @property
    def has_service_access(self) -> bool:
        """서비스 이용 권한. 슈퍼유저는 승인 절차 없이 통과한다."""
        return bool(self.is_superuser or self.is_approved)


class UserProfile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="profile")
    # autobot 통합 후 서버 IP/포트/상태 필드 제거 (2026-04-17)
    # autobot_server_ip, autobot_server_port, server_status, last_connection 삭제됨
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.username}의 프로필"


class FavoriteStock(models.Model):
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="favorite_stocks"
    )
    stock_code = models.CharField(max_length=10)
    stock_name = models.CharField(max_length=100)
    memo = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ["user", "stock_code"]

    def __str__(self):
        return f"{self.user.username} - {self.stock_name}"


class TradingConfig(models.Model):
    TRADING_MODES = [
        ("manual", "Manual"),
        ("atr", "Turtle(ATR)"),
    ]

    STRATEGY_TYPES = [
        ("mtt", "MTT (Minervini Trend Template)"),
        ("weekly_high", "52주 신고가"),
        ("fifty_day_high", "50일 신고가"),
        ("daily_top50", "일일 Top50"),
        ("htf", "High Tight Flag"),
        ("theme_surge", "급등테마주"),
    ]

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="trading_configs"
    )
    stock_code = models.CharField(max_length=10)  # 종목 코드
    stock_name = models.CharField(max_length=100)  # 종목명
    trading_mode = models.CharField(max_length=20, choices=TRADING_MODES)  # 매매 모드
    strategy_type = models.CharField(
        max_length=20, choices=STRATEGY_TYPES, default="mtt"
    )  # 전략 타입
    max_loss = models.FloatField(null=True, blank=True)  # 최대손실(%)
    stop_loss = models.FloatField(null=True, blank=True)  # 손절가(%)
    take_profit = models.FloatField(null=True, blank=True)  # 익절가(%)
    pyramiding_count = models.IntegerField(default=0)  # 피라미딩 횟수
    entry_point = models.FloatField(null=True, blank=True)  # 1차 진입시점 가격
    pyramiding_entries = models.JSONField(
        default=list, blank=True
    )  # 2차, 3차... 진입시점 배열
    positions = models.JSONField(
        default=list, blank=True
    )  # 1차, 2차, 3차... 포지션 비율 배열
    is_active = models.BooleanField(default=True)  # 활성화 여부
    trailing_stop_peak_price = models.FloatField(null=True, blank=True)  # 트레일링 스탑 고점 추적
    staged_exit_completed_stages = models.JSONField(default=list, blank=True)  # 완료된 분할 익절 단계 [1, 2]

    # ── 급등테마주 전용 청산 상태 ───────────────────────────
    # 손절가·1T 폭은 진입 신호(눌림 저점 → 돌파가)로 결정되므로 진입 시점에 확정해 저장한다.
    theme_pullback_low = models.FloatField(null=True, blank=True)   # 진입 신호의 눌림 저점 = 손절가
    theme_t_value = models.FloatField(null=True, blank=True)        # 1T 상승폭(원) = 돌파가 - 눌림 저점
    theme_trailing_started = models.BooleanField(default=False)     # nT 초과로 트레일링 추적 시작 여부
    # autobot_config_id 제거됨 (autobot 통합, 2026-04-17)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        # 비활성 설정은 날짜별 이력으로 계속 쌓이므로 DB 유니크 제약을 두지 않는다.
        # "활성 설정은 종목·전략당 1건" 규칙은 등록 로직에서 트랜잭션으로 보장한다.
        ordering = ["-updated_at"]

    def __str__(self):
        return f"{self.user.username} - {self.stock_name} ({self.strategy_type}/{self.trading_mode})"


class InvestorFlowSnapshot(models.Model):
    """자동매매 대상 종목의 매매동향(투자자별/외국인·기관/프로그램/회원사) 장중 마지막 스냅샷.

    KIS 매매동향 API는 장중(09:00~15:30 KST)에만 조회 가능하므로, 장 마감 직전에
    자동매매 설정 목록의 종목들에 대해 미리 수집해 두고 장 마감 후 조회할 수 있도록 한다.
    """

    stock_code = models.CharField(max_length=10)
    stock_name = models.CharField(max_length=100, blank=True)
    date = models.DateField()
    investor_today = models.JSONField(default=dict, blank=True)  # 당일 투자자별(개인/외국인/기관) 순매수
    foreign_total = models.JSONField(default=dict, blank=True)  # 외국인/기관 가집계 시간대별
    program_trade = models.JSONField(default=dict, blank=True)  # 프로그램매매 추이
    member_firm = models.JSONField(default=dict, blank=True)  # 회원사별 매매동향
    captured_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ["stock_code", "date"]
        ordering = ["-date", "stock_code"]

    def __str__(self):
        return f"{self.stock_code} - {self.date}"


class TradingDefaults(models.Model):
    """자동매매 기본값 설정 모델"""

    TRADING_MODES = [
        ("manual", "Manual"),
        ("turtle", "Turtle(ATR)"),
    ]

    user = models.OneToOneField(
        User, on_delete=models.CASCADE, related_name="trading_defaults"
    )
    # 매매모드 설정
    trading_mode = models.CharField(
        max_length=20, choices=TRADING_MODES, default="turtle"
    )  # 현재 선택된 매매 모드

    # Manual 모드 설정값들
    manual_max_loss = models.FloatField(default=2.0)  # Manual 최대손실(%)
    manual_stop_loss = models.FloatField(default=8.0)  # Manual 손절가(%)
    manual_take_profit = models.FloatField(null=True, blank=True)  # Manual 익절가(%)
    manual_pyramiding_count = models.IntegerField(default=0)  # Manual 피라미딩 횟수
    manual_position_size = models.FloatField(default=100.0)  # Manual 포지션 크기(%)
    manual_positions = models.JSONField(
        default=default_manual_positions, blank=True
    )  # Manual 포지션 비율 배열
    manual_pyramiding_entries = models.JSONField(
        default=list, blank=True
    )  # Manual 진입시점 배열
    manual_use_trailing_stop = models.BooleanField(
        default=True
    )  # Manual 트레일링 스탑 사용
    manual_trailing_stop_trigger = models.FloatField(
        default=8.0
    )  # Manual 트레일링 스탑 시작 조건(%)
    manual_trailing_stop_percent = models.FloatField(
        default=8.0
    )  # Manual 트레일링 스탑 비율(%)

    # Turtle(ATR) 모드 설정값들
    turtle_max_loss = models.FloatField(default=2.0)  # Turtle 최대손실(ATR)
    turtle_stop_loss = models.FloatField(default=2.0)  # Turtle 손절가(ATR)
    turtle_take_profit = models.FloatField(null=True, blank=True)  # Turtle 익절가(ATR)
    turtle_pyramiding_count = models.IntegerField(default=3)  # Turtle 피라미딩 횟수
    turtle_position_size = models.FloatField(default=25.0)  # Turtle 포지션 크기(%)
    turtle_positions = models.JSONField(
        default=default_turtle_positions, blank=True
    )  # Turtle 포지션 비율 배열
    turtle_pyramiding_entries = models.JSONField(
        default=default_turtle_pyramiding_entries, blank=True
    )  # Turtle 진입시점 배열
    turtle_use_trailing_stop = models.BooleanField(
        default=True
    )  # Turtle 트레일링 스탑 사용
    turtle_trailing_stop_trigger = models.FloatField(
        default=2.0
    )  # Turtle 트레일링 스탑 시작 조건(ATR)
    turtle_trailing_stop_percent = models.FloatField(
        default=3.0
    )  # Turtle 트레일링 스탑 비율(ATR)

    # 진입/청산 기본값 (공통)
    default_entry_trigger = models.FloatField(
        default=1.0
    )  # 기본 진입 트리거 (ATR 배수)
    default_exit_trigger = models.FloatField(default=2.0)  # 기본 청산 트리거 (ATR 배수)

    # 분할 익절 설정
    STAGED_EXIT_TYPES = [
        ("none", "미사용"),
        ("ma", "이동평균선"),
        ("dead_cross", "데드크로스"),
        ("new_low", "N일 신저가"),
    ]
    staged_exit_type = models.CharField(
        max_length=20, choices=STAGED_EXIT_TYPES, default="none"
    )  # 분할 익절 방식

    # 이동평균선 분할 익절
    ma_stage1_period   = models.IntegerField(default=5)    # 1단계 이동평균 기간
    ma_stage1_sell_pct = models.FloatField(default=30.0)   # 1단계 매도 비율(%)
    ma_stage2_period   = models.IntegerField(default=20)   # 2단계 이동평균 기간
    ma_stage2_sell_pct = models.FloatField(default=50.0)   # 2단계 매도 비율(%)
    ma_stage3_period   = models.IntegerField(default=60)   # 3단계 이동평균 기간
    ma_stage3_sell_pct = models.FloatField(default=100.0)  # 3단계 매도 비율(%)

    # 데드크로스 분할 익절
    dc_stage1_short    = models.IntegerField(default=5)    # 1단계 단기 MA
    dc_stage1_long     = models.IntegerField(default=10)   # 1단계 장기 MA
    dc_stage1_sell_pct = models.FloatField(default=30.0)   # 1단계 매도 비율(%)
    dc_stage2_short    = models.IntegerField(default=10)   # 2단계 단기 MA
    dc_stage2_long     = models.IntegerField(default=30)   # 2단계 장기 MA
    dc_stage2_sell_pct = models.FloatField(default=50.0)   # 2단계 매도 비율(%)
    dc_stage3_short    = models.IntegerField(default=30)   # 3단계 단기 MA
    dc_stage3_long     = models.IntegerField(default=60)   # 3단계 장기 MA
    dc_stage3_sell_pct = models.FloatField(default=100.0)  # 3단계 매도 비율(%)

    # N일 신저가 분할 익절
    nl_stage1_days     = models.IntegerField(default=5)    # 1단계 기간
    nl_stage1_sell_pct = models.FloatField(default=30.0)   # 1단계 매도 비율(%)
    nl_stage2_days     = models.IntegerField(default=10)   # 2단계 기간
    nl_stage2_sell_pct = models.FloatField(default=50.0)   # 2단계 매도 비율(%)
    nl_stage3_days     = models.IntegerField(default=20)   # 3단계 기간
    nl_stage3_sell_pct = models.FloatField(default=100.0)  # 3단계 매도 비율(%)

    # ── 급등테마주 전략 설정 ─────────────────────────────────
    # 진입만 별도 로직(테마 급등 + 1분봉 눌림목 돌파 + 외국인 수급)을 쓰고,
    # 익절/손절/트레일링스탑/분할익절은 위 Manual 기본값을 그대로 따른다.
    theme_surge_enabled = models.BooleanField(default=False)          # 급등테마주 자동매매 사용
    theme_surge_max_candidates = models.IntegerField(default=5)       # 동시 추적 최대 후보 종목 수
    theme_surge_min_fluctuation = models.FloatField(default=3.0)      # 급등 테마 판정 등락률(%)
    theme_surge_min_trading_value = models.BigIntegerField(
        default=50_000_000_000
    )                                                                  # 급등 테마 판정 거래대금 하한(원)
    theme_surge_use_foreign_filter = models.BooleanField(default=True)  # 외국인 매수세 필터 사용

    # ── 급등테마주 청산 설정 (데이 트레이딩 전용) ───────────
    # Manual 기본값(손절 8% / 트레일링 트리거 8%)은 스윙용이라 1분봉 진입 로직과
    # 시간축이 맞지 않는다. 그래서 청산도 이 전략 전용 값을 따로 둔다.
    theme_surge_use_own_exit = models.BooleanField(default=True)      # 전용 청산 규칙 사용(끄면 기존 Manual 설정)
    theme_surge_max_loss = models.FloatField(default=1.0)             # 손절 시 감수할 계좌 손실(%) — 배팅사이즈 기준
    theme_surge_max_position_pct = models.FloatField(default=20.0)    # 1종목 최대 비중(계좌 대비 %) — 얕은 손절폭 과배팅 차단
    theme_surge_entry_stages = models.JSONField(
        default=default_theme_surge_entry_stages, blank=True
    )  # 분할 진입 차수 [{"t": T배수, "weight_pct": 비중}] — n차 회차 자유 설정
    theme_surge_exit_stages = models.JSONField(
        default=default_theme_surge_exit_stages, blank=True
    )  # 분할 익절 차수 [{"t": 배수, "sell_pct": 청산비율}] — n차 nT 자유 설정

    theme_surge_use_trailing = models.BooleanField(default=True)      # 잔여 물량 트레일링 사용
    theme_surge_trailing_start_t = models.FloatField(default=1.5)     # 이 배수(T) 초과 시부터 추적 시작
    THEME_SURGE_BAR_UNITS = [
        ("1m", "1분봉"),
        ("5m", "5분봉"),
        ("1d", "일봉"),
    ]
    theme_surge_trailing_bar_unit = models.CharField(
        max_length=4, choices=THEME_SURGE_BAR_UNITS, default="1m"
    )  # 최저점 판정에 쓸 봉 단위
    theme_surge_trailing_bar_count = models.IntegerField(default=3)   # 직전 N봉 최저점 이탈 시 청산

    theme_surge_force_exit_enabled = models.BooleanField(default=True)  # 당일 강제 청산 사용
    theme_surge_force_exit_time = models.TimeField(
        default=default_theme_surge_force_exit_time
    )  # 강제 청산 시각 (오버나이트 갭 리스크 차단)

    # ── 급등테마주 오버나이트 보유 ───────────────────────────
    # 강제청산 시각에 아래 수급 조건 중 지정 개수 이상이 충족되면 잔량을 익일로
    # 이월한다. 다음 날에도 같은 조건을 재평가하고, 보유 거래일이 상한에 도달하면
    # 조건과 무관하게 전량 청산한다.
    theme_surge_overnight_enabled = models.BooleanField(default=False)  # 수급 충족 시 익일 이월
    theme_surge_overnight_conditions = models.JSONField(
        default=default_theme_surge_overnight_conditions, blank=True
    )  # 평가할 조건 키 ["foreign","institution","program","shinhan_top5"]
    theme_surge_overnight_min_count = models.IntegerField(default=2)  # 이월에 필요한 충족 개수
    theme_surge_overnight_max_days = models.IntegerField(default=3)   # 이 보유 거래일차에 조건 무관 강제청산
    theme_surge_overnight_min_profit_r = models.FloatField(default=0.5)   # 평가손익이 +이 R 이상일 때만 이월
    theme_surge_overnight_breakeven_stop = models.BooleanField(default=True)  # 이월 시 손절가를 평단으로 상향

    # ── 급등테마주 신규 진입 리스크 게이트 (docs/13 Phase 1) ──
    theme_surge_daily_max_losses = models.IntegerField(default=1)     # 당일 손실 라운드 수 한도 (0=미사용)
    theme_surge_daily_max_loss_pct = models.FloatField(default=1.5)   # 당일 실현손실 한도(계좌 대비 %, 0=미사용)
    theme_surge_entry_cutoff = models.TimeField(
        default=default_theme_surge_entry_cutoff
    )  # 이 시각 이후 신규 진입 금지

    # ── 매매 안전장치 (킬스위치 · 손실한도 전체중지 · 1회 주문금액 상한) ──
    global_kill_switch = models.BooleanField(default=False)              # 전역 킬스위치 (모든 신규 주문 차단)
    halt_all_trading_on_daily_loss = models.BooleanField(default=False)  # 일일 손실한도 도달 시 전체 매매 중지
    max_order_amount_pct = models.FloatField(
        null=True, blank=True, default=None
    )  # 1회 주문금액 상한(%, None이면 모의계좌 미적용 / 실계좌 기본 5.0%)

    # ── 종목 화면 재무 필터 기본값 ───────────────────────────
    # MTT · 52주 신고가 등 종목 목록 화면의 재무 필터 초기값.
    # null 이면 해당 조건을 걸지 않는다(= 전체 표시).
    screener_min_revenue_growth = models.FloatField(
        null=True, blank=True
    )  # 매출증가율 하한(%)
    screener_min_op_profit_growth = models.FloatField(
        null=True, blank=True
    )  # 영업이익증가율 하한(%)
    screener_min_op_margin = models.FloatField(
        null=True, blank=True
    )  # 영업이익률 하한(%)

    # 메타데이터
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.username}의 자동매매 기본값 설정"

    class Meta:
        verbose_name = "자동매매 기본값 설정"
        verbose_name_plural = "자동매매 기본값 설정들"


class TradingResult(models.Model):
    TRADE_TYPES = [
        ("BUY", "매수"),
        ("SELL", "매도"),
    ]

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="trading_results"
    )
    trading_config = models.ForeignKey(
        TradingConfig,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="results",
    )  # 관련 자동매매 설정
    stock_code = models.CharField(max_length=10)
    stock_name = models.CharField(max_length=100)
    trade_type = models.CharField(max_length=10, choices=TRADE_TYPES)
    quantity = models.IntegerField()
    price = models.DecimalField(max_digits=12, decimal_places=2)
    total_amount = models.DecimalField(max_digits=15, decimal_places=2)
    profit_loss = models.DecimalField(
        max_digits=15, decimal_places=2, null=True, blank=True
    )
    trade_date = models.DateTimeField()
    review = models.TextField(blank=True)  # 매매복기
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-trade_date"]

    def __str__(self):
        return f"{self.user.username} - {self.stock_name} {self.trade_type}"


class TradingSummary(models.Model):
    """매매복기를 위한 종목별 거래 요약 모델"""
    
    TRADING_MODES = [
        ("manual", "Manual"),
        ("turtle", "Turtle"),
    ]
    
    FINAL_STATUS = [
        ("CLOSED", "Closed"),
        ("HOLDING", "Holding"),
    ]
    
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="trading_summaries"
    )
    stock_code = models.CharField(max_length=10)  # 종목 코드
    stock_name = models.CharField(max_length=100)  # 종목명
    first_entry_date = models.DateTimeField(null=True, blank=True)  # 첫 매수일
    last_exit_date = models.DateTimeField(null=True, blank=True)  # 마지막 매도일
    total_buy_amount = models.BigIntegerField(default=0)  # 총 매수 금액
    total_sell_amount = models.BigIntegerField(default=0)  # 총 매도 금액
    total_profit_loss = models.BigIntegerField(default=0)  # 총 손익
    profit_loss_percent = models.FloatField(default=0.0)  # 손익률 (%)
    max_drawdown = models.FloatField(null=True, blank=True)  # 최대 손실률
    holding_days = models.FloatField(default=0.0)  # 보유 일수
    entry_count = models.IntegerField(default=0)  # 매수 횟수
    exit_count = models.IntegerField(default=0)  # 매도 횟수
    trading_mode = models.CharField(max_length=20, choices=TRADING_MODES)  # 거래 모드
    win_rate = models.FloatField(default=0.0)  # 승률
    avg_holding_days = models.FloatField(default=0.0)  # 평균 보유 일수
    max_profit_percent = models.FloatField(null=True, blank=True)  # 최대 수익률
    final_status = models.CharField(max_length=10, choices=FINAL_STATUS)  # 최종 상태
    memo = models.TextField(blank=True)  # 사용자 메모
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = "trading_summary"
        ordering = ["-updated_at"]
        unique_together = ["user", "stock_code", "first_entry_date"]
        indexes = [
            models.Index(fields=["user", "final_status"]),
            models.Index(fields=["user", "trading_mode"]),
            models.Index(fields=["stock_code"]),
        ]
    
    def __str__(self):
        return f"{self.user.username} - {self.stock_name} ({self.final_status})"


class TradeEntry(models.Model):
    """
    KIS API를 통한 실제 매매 체결 기록.

    과거 autobot(FastAPI)이 관리하던 개별 주문 내역을 Django DB로 통합.
    TradingConfig → 전략 설정, TradingSummary → 종목별 집계와 연결된다.
    """

    TRADE_TYPES = [
        ("BUY", "매수"),
        ("SELL", "매도"),
    ]

    ORDER_STATUS = [
        ("SUBMITTED", "주문접수"),
        ("FILLED", "체결완료"),
        ("PARTIAL", "부분체결"),
        ("CANCELLED", "취소"),
        ("FAILED", "실패"),
    ]

    ENTRY_TYPES = [
        ("INITIAL", "최초진입"),
        ("PYRAMIDING", "피라미딩"),
        ("EXIT_PARTIAL", "부분청산"),
        ("EXIT_FULL", "전량청산"),
        ("STOP_LOSS", "손절"),
        ("TRAILING_STOP", "트레일링스탑"),
        ("LEDGER_ADJUSTMENT", "장부정리"),
    ]

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="trade_entries"
    )
    trading_config = models.ForeignKey(
        TradingConfig,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="entries",
    )
    trading_summary = models.ForeignKey(
        TradingSummary,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="entries",
    )

    stock_code = models.CharField(max_length=10)   # 종목 코드
    stock_name = models.CharField(max_length=100)  # 종목명

    trade_type = models.CharField(max_length=10, choices=TRADE_TYPES)  # 매수/매도
    entry_type = models.CharField(
        max_length=20, choices=ENTRY_TYPES, default="INITIAL"
    )  # 진입/청산 유형

    # ── 주문 정보 ──────────────────────────────
    order_no = models.CharField(max_length=20, blank=True)  # KIS 주문번호
    order_quantity = models.IntegerField(default=0)         # 주문 수량
    order_price = models.DecimalField(
        max_digits=12, decimal_places=2, default=0
    )  # 주문가 (0=시장가)

    # ── 체결 정보 ──────────────────────────────
    filled_quantity = models.IntegerField(default=0)   # 체결 수량
    filled_price = models.DecimalField(
        max_digits=12, decimal_places=2, default=0
    )  # 평균 체결가
    filled_amount = models.DecimalField(
        max_digits=15, decimal_places=2, default=0
    )  # 체결 금액 (filled_price × filled_quantity)

    # ── 손익 (매도 시) ─────────────────────────
    profit_loss = models.DecimalField(
        max_digits=15, decimal_places=2, null=True, blank=True
    )  # 손익 금액
    profit_loss_percent = models.FloatField(null=True, blank=True)  # 손익률 (%)

    status = models.CharField(
        max_length=20, choices=ORDER_STATUS, default="SUBMITTED"
    )  # 주문 상태

    # ── ATR 기반 매매 보조 정보 ───────────────
    atr_value = models.FloatField(null=True, blank=True)    # 진입 시 ATR 값
    stop_price = models.DecimalField(
        max_digits=12, decimal_places=2, null=True, blank=True
    )  # 손절가

    note = models.TextField(blank=True)  # 비고/메모

    ordered_at = models.DateTimeField(null=True, blank=True)  # 주문 시각
    filled_at = models.DateTimeField(null=True, blank=True)   # 체결 시각
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "trade_entry"
        ordering = ["-ordered_at"]
        indexes = [
            models.Index(fields=["user", "stock_code"]),
            models.Index(fields=["user", "status"]),
            models.Index(fields=["order_no"]),
        ]

    def __str__(self):
        return (
            f"{self.user.username} - {self.stock_name} "
            f"{self.trade_type} {self.filled_quantity}주 ({self.status})"
        )


class StockMinuteOhlcv(models.Model):
    """자동매매 대상 종목의 분봉 OHLCV (트레이딩 사이클에서 D-1분 단위 수집)."""

    stock_code = models.CharField(max_length=10, db_index=True)
    bar_datetime = models.DateTimeField()  # KST 기준 분봉 시작 시각 (초=0)
    open = models.FloatField(default=0.0)
    high = models.FloatField(default=0.0)
    low = models.FloatField(default=0.0)
    close = models.FloatField(default=0.0)
    volume = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "stock_minute_ohlcv"
        unique_together = [("stock_code", "bar_datetime")]
        ordering = ["stock_code", "bar_datetime"]
        indexes = [
            models.Index(fields=["stock_code", "bar_datetime"], name="idx_smo_code_dt"),
        ]

    def __str__(self):
        return f"{self.stock_code} {self.bar_datetime}"


class ThemeSnapshot(models.Model):
    """토스증권 '지금 뜨는 산업' 5분 단위 스냅샷 (테마 1개 = 1행).

    09:00~15:30 사이 5분마다 수집하며, 하루치를 모으면 그대로 급등 테마 타임라인이 된다.
    """

    date = models.DateField(db_index=True)
    slot_time = models.TimeField()                        # 5분 슬롯 시각 (09:00 ~ 15:30)
    tics_id = models.IntegerField()                       # 토스 산업분류(TICS) ID
    theme_name = models.CharField(max_length=100)         # 테마명
    rank = models.IntegerField()                          # 해당 슬롯 내 등락률 순위
    fluctuation_rate = models.FloatField(default=0.0)     # 테마 등락률(%) — 예: 7.44
    trading_value = models.BigIntegerField(default=0)     # 테마 거래대금(원)
    market_cap = models.BigIntegerField(default=0)        # 테마 시가총액(원)
    stock_count = models.IntegerField(default=0)          # 테마 구성 종목 수
    is_surge = models.BooleanField(default=False)         # 급등 테마 판정 여부
    surge_reason = models.CharField(max_length=200, blank=True)  # 급등 판정 근거
    momentum = models.FloatField(default=0.0)             # 직전 슬롯 대비 등락률 변화(%p)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "theme_snapshot"
        unique_together = [("date", "slot_time", "tics_id")]
        ordering = ["-date", "slot_time", "rank"]
        indexes = [
            models.Index(fields=["date", "slot_time"], name="idx_ts_date_slot"),
            models.Index(fields=["date", "is_surge"], name="idx_ts_date_surge"),
        ]

    def __str__(self):
        return f"{self.date} {self.slot_time} {self.theme_name} ({self.fluctuation_rate:+.2f}%)"


class ThemeLeaderCandidate(models.Model):
    """급등 테마의 주도주 후보 (거래대금 + 상승률 복합 점수 기준 상위 N개)."""

    snapshot = models.ForeignKey(
        ThemeSnapshot, on_delete=models.CASCADE, related_name="leaders"
    )
    date = models.DateField(db_index=True)      # snapshot.date 비정규화 (타임라인 조회용)
    slot_time = models.TimeField()
    tics_id = models.IntegerField()
    theme_name = models.CharField(max_length=100)

    stock_code = models.CharField(max_length=10)   # 6자리 종목코드
    stock_name = models.CharField(max_length=100)
    price = models.FloatField(default=0.0)         # 스냅샷 시점 가격
    change_rate = models.FloatField(default=0.0)   # 상승률(%)
    trading_value = models.BigIntegerField(default=0)  # 거래대금(원)
    market_cap = models.BigIntegerField(default=0)

    score = models.FloatField(default=0.0)         # 거래대금·상승률 복합 점수 (0~1)
    rank_in_theme = models.IntegerField(default=0)  # 테마 내 순위 (1 = 1등 종목)
    is_selected = models.BooleanField(default=False)  # 자동매매 후보로 등록되었는지
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "theme_leader_candidate"
        unique_together = [("snapshot", "stock_code")]
        ordering = ["-date", "slot_time", "rank_in_theme"]
        indexes = [
            models.Index(fields=["date", "stock_code"], name="idx_tlc_date_code"),
            models.Index(fields=["date", "is_selected"], name="idx_tlc_date_sel"),
        ]

    def __str__(self):
        return f"{self.date} {self.theme_name} #{self.rank_in_theme} {self.stock_name}"


class ThemeEntrySignal(models.Model):
    """급등테마주 후보에 대한 1분봉 진입 조건 판정 로그.

    눌림목 → 전고점 돌파 → 외국인 매수세 3단 조건을 매 사이클 평가한 결과를 남겨
    타임라인에 진입 시점 마커로 표시하고, 미진입 사유를 추적한다.
    """

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="theme_entry_signals"
    )
    date = models.DateField(db_index=True)
    checked_at = models.DateTimeField()
    tics_id = models.IntegerField(default=0)
    theme_name = models.CharField(max_length=100, blank=True)
    stock_code = models.CharField(max_length=10)
    stock_name = models.CharField(max_length=100)

    price = models.FloatField(default=0.0)             # 판정 시점 현재가
    prev_high = models.FloatField(null=True, blank=True)      # 직전 스윙 고점(전고점)
    pullback_low = models.FloatField(null=True, blank=True)   # 눌림목 저점
    pullback_pct = models.FloatField(null=True, blank=True)   # 전고점 대비 눌림 깊이(%)
    volume_ratio = models.FloatField(null=True, blank=True)   # 돌파봉 거래량 / 평균 거래량
    foreign_net_buy = models.BigIntegerField(null=True, blank=True)  # 외국인 순매수(주)

    has_pullback = models.BooleanField(default=False)  # 눌림목 성립
    has_breakout = models.BooleanField(default=False)  # 전고점 돌파
    has_foreign_buying = models.BooleanField(default=False)  # 외국인 매수세 포착
    passed = models.BooleanField(default=False)        # 3단 조건 모두 충족
    executed = models.BooleanField(default=False)      # 실제 매수 주문 실행
    reason = models.CharField(max_length=300, blank=True)  # 판정 사유

    # ── 진입 맥락 (성과 분해·섀도 필터 검증용, docs/13 Phase 0) ──
    theme_fluctuation = models.FloatField(null=True, blank=True)   # 판정 시점 테마 등락률(%)
    day_trade_seq = models.IntegerField(null=True, blank=True)     # 이 판정이 진입하면 당일 몇 번째 라운드인지
    day_realized_losses = models.IntegerField(null=True, blank=True)  # 판정 시점까지 당일 손실 라운드 수
    gate_flags = models.JSONField(default=dict, blank=True)        # 리스크 게이트·섀도 필터 판정 결과
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "theme_entry_signal"
        ordering = ["-checked_at"]
        indexes = [
            models.Index(fields=["user", "date"], name="idx_tes_user_date"),
            models.Index(fields=["date", "stock_code"], name="idx_tes_date_code"),
            models.Index(fields=["user", "date", "passed"], name="idx_tes_passed"),
        ]

    def __str__(self):
        status = "진입" if self.executed else ("충족" if self.passed else "대기")
        return f"{self.checked_at:%H:%M} {self.stock_name} [{status}]"


class ThemeExitSignal(models.Model):
    """급등테마주 포지션의 강제 청산 시각 판정 로그.

    강제 청산 시각에 '당일 청산 / 익일 이월(오버나이트)' 중 무엇을 골랐는지와,
    오버나이트를 평가했다면 그 수급 4조건 분석 결과를 남겨 타임라인에 표시한다.
    (user, date, stock_code) 당 하나이며 장중 마지막 판정으로 갱신된다.
    """

    DECISIONS = [
        ("overnight", "익일 이월"),
        ("force_exit", "당일 강제청산"),
        ("max_days", "보유기간 만료 청산"),
        ("stop_loss", "손절 청산"),
        ("trailing", "트레일링 청산"),
        ("staged", "분할 익절"),
        ("hold", "유예/보류"),
        ("force_exit_failed", "강제청산 실패(가격조회 오류)"),
    ]

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="theme_exit_signals"
    )
    date = models.DateField(db_index=True)
    checked_at = models.DateTimeField()
    tics_id = models.IntegerField(default=0)
    theme_name = models.CharField(max_length=100, blank=True)
    stock_code = models.CharField(max_length=10)
    stock_name = models.CharField(max_length=100)

    force_exit_time = models.TimeField()
    days_held = models.IntegerField(default=1)          # 보유 거래일 수 (진입일 = 1)
    decision = models.CharField(max_length=20, choices=DECISIONS)
    reason = models.CharField(max_length=300, blank=True)

    # 오버나이트 수급 분석 (평가한 경우에만 채워진다)
    overnight_evaluated = models.BooleanField(default=False)
    overnight_available = models.BooleanField(default=False)  # 4조건 조회 성공 여부
    overnight_conditions = models.JSONField(default=list, blank=True)  # 평가한 조건 키
    overnight_met = models.JSONField(default=dict, blank=True)         # {조건키: 충족여부}
    overnight_met_count = models.IntegerField(default=0)
    overnight_required = models.IntegerField(default=0)
    overnight_detail = models.CharField(max_length=500, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "theme_exit_signal"
        ordering = ["-checked_at"]
        unique_together = ["user", "date", "stock_code"]
        indexes = [
            models.Index(fields=["user", "date"], name="idx_txs_user_date"),
        ]

    def __str__(self):
        return f"{self.checked_at:%H:%M} {self.stock_name} [{self.get_decision_display()}]"


class DailyAccountSnapshot(models.Model):
    """일별 계좌 잔고 스냅샷 (차트용)"""

    user = models.ForeignKey(
        "myweb.User", on_delete=models.CASCADE, related_name="account_snapshots"
    )
    date = models.DateField()
    total_money = models.BigIntegerField(default=0)       # 총 평가금액
    stock_money = models.BigIntegerField(default=0)       # 주식 평가금액
    remain_money = models.BigIntegerField(default=0)      # 예수금
    stock_revenue = models.BigIntegerField(default=0)     # 순이익
    confirmed_capital = models.BigIntegerField(default=0) # 납입원금

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "daily_account_snapshot"
        unique_together = [("user", "date")]
        ordering = ["date"]

    def __str__(self):
        return f"{self.user.username} - {self.date} 총잔고:{self.total_money:,}"


class KisAccount(models.Model):
    """사용자별 KIS(한국투자증권) 계좌.

    앱키·시크릿은 dolpha.crypto로 암호화해 저장한다. 평문 접근은
    decrypted_app_key / decrypted_app_secret 프로퍼티만 사용한다.
    """

    ACCOUNT_TYPES = [
        ("REAL", "실계좌"),
        ("VIRTUAL", "가상계좌"),
    ]

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="kis_accounts"
    )
    name = models.CharField(max_length=50)  # 사용자가 붙이는 별칭 (예: "메인 실계좌")
    account_type = models.CharField(
        max_length=10, choices=ACCOUNT_TYPES, default="VIRTUAL"
    )
    account_no = models.CharField(max_length=20)          # 계좌번호 앞 8자리 (CANO)
    account_cd = models.CharField(max_length=4, default="01")  # 상품코드 (ACNT_PRDT_CD)
    encrypted_app_key = models.TextField()                # 암호화된 앱키
    encrypted_app_secret = models.TextField()             # 암호화된 앱시크릿
    is_default = models.BooleanField(default=False)       # 전략 미지정 시 사용할 계좌
    is_active = models.BooleanField(default=True)
    real_order_confirmed = models.BooleanField(default=False)  # 실계좌(REAL) 주문 확인 플래그

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "kis_account"
        unique_together = [("user", "name")]
        ordering = ["-is_default", "account_type", "name"]

    def __str__(self):
        return f"{self.user.username} - {self.name} ({self.account_type})"

    @property
    def is_virtual(self) -> bool:
        return self.account_type == "VIRTUAL"

    @property
    def decrypted_app_key(self) -> str:
        from dolpha.crypto import decrypt

        return decrypt(self.encrypted_app_key)

    @property
    def decrypted_app_secret(self) -> str:
        from dolpha.crypto import decrypt

        return decrypt(self.encrypted_app_secret)

    def set_app_key(self, app_key: str) -> None:
        from dolpha.crypto import encrypt

        self.encrypted_app_key = encrypt(app_key)

    def set_app_secret(self, app_secret: str) -> None:
        from dolpha.crypto import encrypt

        self.encrypted_app_secret = encrypt(app_secret)


class StrategyAccount(models.Model):
    """전략별 거래 계좌 지정.

    행이 없는 전략은 사용자의 기본 계좌(KisAccount.is_default)를 따른다.
    """

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="strategy_accounts"
    )
    strategy_type = models.CharField(
        max_length=20, choices=TradingConfig.STRATEGY_TYPES
    )
    account = models.ForeignKey(
        KisAccount, on_delete=models.CASCADE, related_name="strategy_assignments"
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "strategy_account"
        unique_together = [("user", "strategy_type")]
        ordering = ["strategy_type"]

    def __str__(self):
        return f"{self.user.username} - {self.strategy_type} → {self.account.name}"
