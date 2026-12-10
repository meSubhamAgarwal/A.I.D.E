"""System resource metrics (CPU, RAM, and AIDE process memory) via psutil."""

from __future__ import annotations

import os
from typing import Any

import psutil


def get_system_stats() -> dict[str, Any]:
    """Return CPU %, overall system RAM stats, and AIDE's own memory footprint."""
    cpu_pct = float(psutil.cpu_percent(interval=None))
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    aide_rss = proc.memory_info().rss
    # Include child processes spawned by AIDE (e.g. WebView2 renderer when active)
    for child in proc.children(recursive=True):
        try:
            name = (child.name() or "").lower()
            if "webview" in name or "python" in name:
                aide_rss += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    return {
        "cpu_percent": round(cpu_pct, 1),
        "ram_percent": round(float(vm.percent), 1),
        "ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "aide_ram_mb": round(aide_rss / (1024 ** 2), 1),
        "cpu_cores": psutil.cpu_count(logical=True) or 1,
    }

