import os
import sys

from django.apps import AppConfig
from django.conf import settings

_SKIP_MANAGEMENT_COMMANDS = {
    "test",
    "migrate",
    "makemigrations",
    "shell",
    "shell_plus",
    "collectstatic",
    "check",
    "createsuperuser",
    "showmigrations",
    "dbshell",
}


def should_start_scheduler(argv=None, environ=None):
    """실제 웹 서버 프로세스에서만 스케줄러를 1회 시작할지 판별한다."""
    if not getattr(settings, "SCHEDULER_DEFAULT", False):
        return False

    args = list(sys.argv if argv is None else argv)
    env = os.environ if environ is None else environ

    if any(cmd in args for cmd in _SKIP_MANAGEMENT_COMMANDS):
        return False

    if "runserver" in args:
        if "--noreload" in args:
            return True
        # runserver autoreload 모드에서는 리로더 부모 프로세스를 건너뛰고 실제 서버 프로세스(RUN_MAIN=true)에서만 시작
        return env.get("RUN_MAIN") == "true"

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