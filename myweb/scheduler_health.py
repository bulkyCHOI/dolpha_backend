"""스케줄러 생존 헬스체크 (스케줄러 프로세스와 독립된 외부 프로세스에서 실행).

운영 스케줄러가 죽거나 다른 프로세스에 가로채이면 스케줄러 안의 잡(morning_health_check 등)으로는
감지할 수 없으므로, launchd/cron이 `manage.py scheduler_healthcheck`를 주기 실행해 아래를 확인한다.
- 장 시간대에 스케줄러 파일 락 보유 프로세스가 있는지
- auto_trading_cycle / theme_surge_scan 마지막 실행이 STALE_THRESHOLD 이상 끊기지 않았는지
"""

import fcntl
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta

MONITORED_JOB_IDS = ("auto_trading_cycle", "theme_surge_scan")
STALE_THRESHOLD = timedelta(minutes=10)
# 같은 문제로 경보를 반복 전송하지 않는 최소 간격
ALERT_COOLDOWN = timedelta(minutes=30)


@dataclass(frozen=True)
class HealthResult:
    problems: tuple = field(default_factory=tuple)

    @property
    def is_ok(self) -> bool:
        return not self.problems


def is_lock_held(lock_path: str) -> bool:
    """락 파일에 다른 프로세스의 flock이 걸려 있는지 확인한다(획득되면 즉시 해제)."""
    if not os.path.exists(lock_path):
        return False
    with open(lock_path, "a+") as fd:
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
        return False


def read_lock_holder(lock_path: str) -> str:
    try:
        with open(lock_path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def evaluate(now: datetime, lock_held: bool, last_runs: dict, lock_holder: str = "") -> HealthResult:
    """장 시간대 스케줄러 상태를 판정한다. now·last_runs는 같은 시간대(aware)여야 한다."""
    problems = []
    if not lock_held:
        problems.append("스케줄러 락 보유 프로세스 없음 (스케줄러 미가동)")

    market_open = now.replace(hour=9, minute=0, second=0, microsecond=0)
    # 개장 직후에는 아직 기준 시간만큼 실행 이력이 쌓이지 않았으므로 staleness 판단을 유예한다
    if now - market_open >= STALE_THRESHOLD:
        for job_id in MONITORED_JOB_IDS:
            last = last_runs.get(job_id)
            if last is None or last < market_open:
                problems.append(f"{job_id}: 오늘 실행 기록 없음")
            elif now - last >= STALE_THRESHOLD:
                minutes = int((now - last).total_seconds() // 60)
                problems.append(f"{job_id}: 마지막 실행 {last:%H:%M:%S} ({minutes}분 전)")

    if problems and lock_held and lock_holder:
        problems.append(f"락 보유 프로세스: {lock_holder}")
    return HealthResult(problems=tuple(problems))


def fetch_last_runs(job_ids=MONITORED_JOB_IDS) -> dict:
    """django_apscheduler 실행 이력에서 잡별 마지막 실행 시각을 조회한다."""
    from django.db.models import Max
    from django_apscheduler.models import DjangoJobExecution

    rows = (
        DjangoJobExecution.objects.filter(job_id__in=job_ids)
        .values("job_id")
        .annotate(last=Max("run_time"))
    )
    return {row["job_id"]: row["last"] for row in rows}


def format_alert(now: datetime, result: HealthResult, host: str) -> str:
    lines = "\n".join(f"• {p}" for p in result.problems)
    return (
        "🔴 [Dolpha 스케줄러 경보]\n\n"
        f"📅 {now:%Y-%m-%d %H:%M:%S}\n🖥️ {host}\n\n{lines}\n\n"
        "운영 runserver 상태와 /tmp/scheduler.log 를 확인하세요."
    )


def should_send_alert(state_path: str, now: datetime, result: HealthResult) -> bool:
    """같은 문제 집합에 대해 ALERT_COOLDOWN 안에는 재전송하지 않는다."""
    state = _load_state(state_path)
    last_sent = state.get("last_sent")
    if state.get("signature") != _signature(result) or not last_sent:
        return True
    try:
        return now - datetime.fromisoformat(last_sent) >= ALERT_COOLDOWN
    except (TypeError, ValueError):
        return True


def record_alert(state_path: str, now: datetime, result: HealthResult) -> None:
    payload = {"signature": _signature(result), "last_sent": now.isoformat()}
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def clear_alert_state(state_path: str) -> None:
    if os.path.exists(state_path):
        os.remove(state_path)


def _signature(result: HealthResult) -> str:
    # 분 단위 숫자가 매번 바뀌어도 같은 종류의 문제로 보도록 잡/유형만 사용
    return "|".join(sorted(p.split(":")[0].split(" (")[0] for p in result.problems))


def _load_state(state_path: str) -> dict:
    try:
        with open(state_path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}
