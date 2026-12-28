import logging
import os
import sys
from pathlib import Path

from django.apps import AppConfig
from django.conf import settings

logger = logging.getLogger("myweb.scheduler")

# 스케줄러 명시 제어 환경변수: "1"이면 화이트리스트 밖에서도 허용(단, 테스트는 예외), "0"이면 항상 금지
SCHEDULER_ENV_VAR = "DOLPHA_SCHEDULER"
# 운영 폴더 경로(환경변수로 덮어쓰기 가능). 이 폴더가 아닌 작업공간에서는 명시 허용 없이 시작하지 않는다.
PRODUCTION_DIR_ENV_VAR = "DOLPHA_PRODUCTION_DIR"
DEFAULT_PRODUCTION_DIR = "/Users/jaesungchoi/Project/Dolpha/backend"

# 스케줄러를 띄울 수 있는 WSGI/ASGI 서버 실행 파일
_SERVER_EXECUTABLES = {"gunicorn", "uwsgi", "daphne", "uvicorn", "hypercorn"}
# manage.py 하위 명령 중 스케줄러를 띄울 수 있는 서버 명령
_SERVER_MANAGEMENT_COMMANDS = {"runserver"}
_TEST_MARKERS = {"test", "pytest", "py.test"}


def _is_test_process(args) -> bool:
    if "pytest" in sys.modules:
        return True
    if getattr(settings, "TESTING", False):
        return True
    if len(args) > 1 and os.path.basename(args[0]) == "manage.py" and args[1] == "test":
        return True
    return any(os.path.basename(a) in _TEST_MARKERS for a in args[:1])


def _is_whitelisted_server(args, env) -> bool:
    if not args:
        return False
    executable = os.path.basename(args[0])
    if executable in _SERVER_EXECUTABLES:
        return True
    if executable != "manage.py" or len(args) < 2:
        return False
    if args[1] not in _SERVER_MANAGEMENT_COMMANDS:
        return False
    if "--noreload" in args:
        return True
    # autoreload 모드에서는 리로더 부모가 아닌 실제 서빙 프로세스(RUN_MAIN=true)에서만 시작
    return env.get("RUN_MAIN") == "true"


def _is_production_dir(base_dir, env) -> bool:
    production_dir = env.get(PRODUCTION_DIR_ENV_VAR, DEFAULT_PRODUCTION_DIR)
    try:
        return Path(base_dir).resolve() == Path(production_dir).resolve()
    except OSError:
        return False


def should_start_scheduler(argv=None, environ=None, base_dir=None):
    """명시한 서버 프로세스 + 운영 폴더에서만 스케줄러를 시작할지 판별한다(화이트리스트).

    - 테스트 프로세스: 어떤 경우에도 시작하지 않는다.
    - DOLPHA_SCHEDULER=0: 항상 금지.
    - DOLPHA_SCHEDULER=1: 서버 명령/작업공간 검사를 건너뛰고 명시 허용.
    - 그 외: runserver 실제 서빙 프로세스·gunicorn 등 서버이면서 운영 폴더일 때만 허용.
    """
    if not getattr(settings, "SCHEDULER_DEFAULT", False):
        return False

    args = list(sys.argv if argv is None else argv)
    env = os.environ if environ is None else environ

    if _is_test_process(args):
        return False

    flag = env.get(SCHEDULER_ENV_VAR, "").strip()
    if flag == "0":
        return False
    if flag == "1":
        return True

    if not _is_whitelisted_server(args, env):
        return False

    base = settings.BASE_DIR if base_dir is None else base_dir
    if not _is_production_dir(base, env):
        message = (
            f"[스케줄러] 운영 폴더가 아닌 작업공간({base})에서는 스케줄러를 시작하지 않습니다. "
            f"꼭 필요하면 {SCHEDULER_ENV_VAR}=1 로 명시 허용하세요."
        )
        logger.warning(message)
        print(message, file=sys.stderr)
        return False
    return True


class MywebConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'myweb'

    def ready(self):
        from . import signals  # noqa: F401
        if should_start_scheduler():
            from .tasks import start
            start()
            print("Scheduler started")
