"""Module entrypoint for `python -m aide` and `pythonw -m aide`."""

from __future__ import annotations

import os
import pathlib
import sys


def _ensure_streams() -> None:
    """When launched via pythonw.exe (GUI mode), stdout/stderr are None; bind them safely."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        log_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / "runtime.log", "a", encoding="utf-8", buffering=1)
    except Exception:
        log_file = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = log_file
    if sys.stderr is None:
        sys.stderr = log_file


if __name__ == "__main__":
    _ensure_streams()
    from .app import main

    main()
