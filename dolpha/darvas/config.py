"""다바스 박스 파라미터."""

CONFIRM_BARS = 3                 # 고점/저점 확정에 필요한 후속 봉 수 (다바스 원전 3일)
MIN_BOX_HEIGHT_PCT = 2.0         # 상단 대비 박스 폭이 이보다 좁으면 노이즈로 보고 버림
TREND_THRESHOLD_PCT = 3.0        # 직전 박스 대비 중심가 변화율이 이 이상이면 상승/하락 박스
FIRST_BOX_LOOKBACK_BARS = 20     # 첫 박스는 이 봉 수 이전 종가와 비교해 추세 분류
TOP_N_DEFAULT = 20
CHART_DAYS_DEFAULT = 250
WARMUP_BARS = 120                # 차트 시작 이전 박스 맥락을 잡기 위한 추가 조회 봉 수

# ── 기울어진 평행 채널 ──────────────────────────────────────
CHANNEL_MIN_BARS = 20            # 채널 확정에 필요한 최소 봉 수
CHANNEL_MAX_BARS = 120           # 직선 가정이 유지된다고 볼 최대 길이
CHANNEL_MAX_WIDTH_PCT = 30.0     # 확정 시점 채널 폭 상한 (이보다 넓으면 시작점을 한 봉 미룸)
CHANNEL_BREAK_TOL_PCT = 2.0      # 전일 채널 대비 종가 이탈 허용폭
CHANNEL_SLOPE_BARS = 20          # 기울기 환산 기준 봉 수
CHANNEL_TREND_THRESHOLD_PCT = 3.0  # 20봉당 중심선 변화율이 이 이상이면 상승/하락 채널
