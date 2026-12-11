# Deletes for tests that remove a file they have just written or linked. On Windows a virus scanner
# or the search indexer can hold a fresh file for a moment, and a delete then fails with WinError 32
# rather than wait: these retry that one error for up to two seconds, and raise any other at once.
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

SHARING_VIOLATION = 32
TRIES = 20
WAIT_S = 0.1


def _held(exc: BaseException) -> bool:
    return getattr(exc, "winerror", None) == SHARING_VIOLATION


def _when_let_go(delete: Callable[[Any], object], path: Any) -> None:
    for _ in range(TRIES - 1):
        try:
            delete(path)
            return
        except PermissionError as exc:
            if not _held(exc):
                raise
            time.sleep(WAIT_S)
    delete(path)


def unlink(path: Path) -> None:
    _when_let_go(os.unlink, path)


def rmtree(path: Path) -> None:
    def again(delete: Callable[[Any], object], failed: Any, exc: BaseException) -> None:
        if not _held(exc):
            raise exc
        _when_let_go(delete, failed)

    shutil.rmtree(path, onexc=again)
