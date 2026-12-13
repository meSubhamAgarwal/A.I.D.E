"""Safe application closer: closes Win32, Electron, and UWP/Store apps gracefully first; confirms force-kill."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
import pathlib
import re
import time
from typing import Any

import psutil

from ..security.audit import AuditLogger
from .app_index import AppIndex, IndexedApp

WM_CLOSE = 0x0010
DWMWA_CLOAKED = 14

# Critical Windows OS, shell, and AIDE runtime executables that AIDE must NEVER close or terminate
PROTECTED_PROCESS_NAMES = {
    "system",
    "registry",
    "idle",
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "winlogon.exe",
    "dwm.exe",
    "explorer.exe",
    "taskmgr.exe",
    "conhost.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "python.exe",
    "pythonw.exe",
    "aide.exe",
    "msedgewebview2.exe",
    "applicationframehost.exe",
    "runtimebroker.exe",
    "searchhost.exe",
    "startmenuexperiencehost.exe",
    "shellexperiencehost.exe",
    "sihost.exe",
    "fontdrvhost.exe",
    "audiodg.exe",
}

_EXE_ALIASES = {
    "calc.exe": {"calculatorapp.exe", "calculator.exe", "calc.exe"},
    "notepad.exe": {"notepad.exe"},
    "mspaint.exe": {"mspaint.exe"},
    "snippingtool.exe": {"snippingtool.exe", "screenclippinghost.exe"},
}

_KNOWN_APP_EXES: dict[str, set[str]] = {
    "calculator": {"calculatorapp.exe", "calculator.exe", "calc.exe"},
    "microsoft store": {"winstore.app.exe"},
    "store": {"winstore.app.exe"},
    "whatsapp": {"whatsapp.exe", "whatsapp.root.exe"},
    "quick share": {"nearby_share.exe", "quickshare.exe"},
    "nearby share": {"nearby_share.exe"},
    "photos": {"photos.exe", "microsoft.photos.exe"},
    "clock": {"time.exe"},
    "antigravity ide": {"antigravity ide.exe", "antigravity.exe"},
    "google chrome": {"chrome.exe"},
    "microsoft edge": {"msedge.exe"},
    "everything": {"everything.exe"},
    "word": {"winword.exe"},
    "word 2016": {"winword.exe"},
    "microsoft word": {"winword.exe"},
    "excel": {"excel.exe"},
    "excel 2016": {"excel.exe"},
    "powerpoint": {"powerpnt.exe"},
    "powerpoint 2016": {"powerpnt.exe"},
    "outlook": {"outlook.exe", "olk.exe"},
    "outlook 2016": {"outlook.exe"},
    "onenote": {"onenote.exe", "onenotem.exe"},
    "onenote 2016": {"onenote.exe"},
    "visual studio code": {"code.exe"},
    "spotify": {"spotify.exe"},
    "vlc media player": {"vlc.exe"},
}

_CLOSE_ALL_PROTECTED_APPS = {
    "aide",
    "a.i.d.e",
    "aide assistant",
    "antigravity",
    "antigravity ide",
}

# Interactive desktop apps included in "close all apps" even if minimized/cloaked across desktops
_FOREGROUND_USER_EXES = {
    "winword.exe",
    "excel.exe",
    "powerpnt.exe",
    "outlook.exe",
    "onenote.exe",
    "notepad.exe",
    "mspaint.exe",
    "calculatorapp.exe",
    "calculator.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "spotify.exe",
    "vlc.exe",
    "whatsapp.exe",
    "whatsapp.root.exe",
    "winstore.app.exe",
    "code.exe",
}

_BROWSER_OR_IDE_EXES = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "opera.exe",
    "antigravity ide.exe",
    "antigravity.exe",
    "code.exe",
}

_SKIP_WINDOW_TITLES = {
    "aide",
    "program manager",
    "windows input experience",
    "default ime",
    "msctfime ui",
}


def _norm_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


_INTERNAL_CHILD_PREFIXES = ("piper", "espeak")


def _aide_protected_pids() -> set[int]:
    """Return AIDE's own PID, entire parent chain, and internal runtime/helper children (not launched user apps)."""
    pids = {os.getpid()}
    try:
        cur = psutil.Process(os.getpid())
        for child in cur.children(recursive=True):
            try:
                cname = (child.name() or "").lower()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                cname = ""
            if cname in PROTECTED_PROCESS_NAMES or cname.startswith(_INTERNAL_CHILD_PREFIXES):
                pids.add(child.pid)
        for parent in cur.parents():
            pids.add(parent.pid)
    except Exception:
        pass
    return pids


def _exe_candidates_for_app(app: IndexedApp) -> tuple[set[str], set[str]]:
    """Return (exact_exe_names, normalized_stems) for matching running processes."""
    names: set[str] = set()
    norms: set[str] = set()

    if app.target_path and app.target_path.lower().endswith(".exe"):
        exe = pathlib.Path(app.target_path).name.lower()
        names.add(exe)
        names.update(_EXE_ALIASES.get(exe, ()))
        norms.add(_norm_slug(exe.removesuffix(".exe")))

    app_key = app.name.lower().strip()
    base_key = re.sub(r"\s+(?:20\d{2}|365|x\d{2})$", "", app_key).strip()
    for key in (app_key, base_key):
        if key in _KNOWN_APP_EXES:
            for e in _KNOWN_APP_EXES[key]:
                names.add(e)
                norms.add(_norm_slug(e.removesuffix(".exe")))

    slug = _norm_slug(app.name)
    if slug:
        names.add(f"{slug}.exe")
        norms.add(slug)

    if app.launch_kind == "uwp" and app.launch_path:
        pkg = app.launch_path.split("!", 1)[0].split("_", 1)[0]
        pkg_slug = _norm_slug(pkg)
        if len(pkg_slug) >= 4:
            norms.add(pkg_slug)

    filtered_names = {n for n in names if n and n not in PROTECTED_PROCESS_NAMES}
    filtered_norms = {s for s in norms if len(s) >= 4 and f"{s}.exe" not in PROTECTED_PROCESS_NAMES}
    return filtered_names, filtered_norms


def _is_window_cloaked(hwnd: int) -> bool:
    try:
        dwmapi = ctypes.windll.dwmapi
        cloaked = ctypes.c_int(0)
        hr = dwmapi.DwmGetWindowAttribute(
            ctypes.c_void_p(hwnd),
            ctypes.c_uint(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def _enum_visible_windows_raw() -> list[dict[str, Any]]:
    """Enumerate visible top-level Windows windows safely via typed 64-bit ctypes calls."""
    if os.name != "nt":
        return []
    user32 = ctypes.windll.user32
    hwnd_t = ctypes.wintypes.HWND
    user32.IsWindowVisible.argtypes = [hwnd_t]
    user32.IsWindowVisible.restype = ctypes.wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [hwnd_t]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [hwnd_t, ctypes.wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [hwnd_t, ctypes.POINTER(ctypes.wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = ctypes.wintypes.DWORD

    windows: list[dict[str, Any]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, hwnd_t, ctypes.wintypes.LPARAM)

    def _cb(hwnd_val, _lparam):
        try:
            hwnd = int(hwnd_val)
            if not user32.IsWindowVisible(hwnd):
                return True
            length = int(user32.GetWindowTextLengthW(hwnd))
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title or title.lower() in _SKIP_WINDOW_TITLES:
                return True
            pid_c = ctypes.wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
            windows.append({"hwnd": hwnd, "pid": int(pid_c.value), "title": title})
        except Exception:
            pass
        return True

    try:
        cb = WNDENUMPROC(_cb)
        user32.EnumWindows(cb, 0)
    except Exception:
        pass
    return windows


def _post_wm_close_hwnds(hwnds: list[int]) -> int:
    if os.name != "nt" or not hwnds:
        return 0
    user32 = ctypes.windll.user32
    hwnd_t = ctypes.wintypes.HWND
    user32.IsWindow.argtypes = [hwnd_t]
    user32.IsWindow.restype = ctypes.wintypes.BOOL
    user32.PostMessageW.argtypes = [hwnd_t, ctypes.wintypes.UINT, ctypes.wintypes.WPARAM, ctypes.wintypes.LPARAM]
    user32.PostMessageW.restype = ctypes.wintypes.BOOL
    sent = 0
    for hwnd in hwnds:
        try:
            if user32.IsWindow(int(hwnd)):
                user32.PostMessageW(int(hwnd), WM_CLOSE, 0, 0)
                sent += 1
        except Exception:
            continue
    return sent


class AppController:
    """Safely inspects and closes running indexed user applications."""

    def __init__(self, app_index: AppIndex, audit: AuditLogger) -> None:
        self._apps = app_index
        self._audit = audit

    @staticmethod
    def _list_visible_windows(protected_pids: set[int]) -> list[dict[str, Any]]:
        """Return visible top-level non-AIDE user windows with process names."""
        raw = _enum_visible_windows_raw()
        out: list[dict[str, Any]] = []
        proc_names: dict[int, str] = {}
        for w in raw:
            pid = w["pid"]
            if pid in protected_pids:
                continue
            pname = proc_names.get(pid)
            if pname is None:
                try:
                    pname = psutil.Process(pid).name().lower()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pname = ""
                proc_names[pid] = pname
            if not pname:
                continue
            if pname in PROTECTED_PROCESS_NAMES and pname != "applicationframehost.exe":
                continue
            # Filter cloaked UWP ghost frames only; keep real Win32/Office windows across desktops
            if pname == "applicationframehost.exe" and _is_window_cloaked(w["hwnd"]):
                continue
            out.append({"hwnd": w["hwnd"], "pid": pid, "pname": pname, "title": w["title"]})
        return out

    def find_running_indexed(self, query: str | None = None) -> list[dict[str, Any]]:
        """Return running indexed apps matching query (visible-window apps when query is None)."""
        protected_pids = _aide_protected_pids()
        running_procs: list[tuple[int, str, str]] = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                pid = int(proc.info["pid"])
                pname = str(proc.info.get("name") or "").lower()
                if pid in protected_pids or not pname or pname in PROTECTED_PROCESS_NAMES:
                    continue
                running_procs.append((pid, pname, _norm_slug(pname.removesuffix(".exe"))))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        vis_windows = self._list_visible_windows(protected_pids)
        vis_by_pid: dict[int, list[int]] = {}
        uwp_windows: list[dict[str, Any]] = []
        for w in vis_windows:
            if w["pname"] == "applicationframehost.exe":
                uwp_windows.append(w)
            else:
                vis_by_pid.setdefault(w["pid"], []).append(w["hwnd"])

        if query:
            cands = self._apps.search_candidates(query, limit=6)
            top_score = cands[0][1] if cands else 0.0
            if top_score >= 90.0:
                apps_to_check = [app for app, sc in cands if sc >= 84.0 or (top_score - sc) <= 8.0]
            else:
                apps_to_check = [app for app, sc in cands if sc >= 68.0]
        else:
            with self._apps._lock:  # noqa: SLF001
                apps_to_check = list(self._apps._apps)  # noqa: SLF001

        matches: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for app in apps_to_check:
            app_low = app.name.lower().strip()
            if app_low in {"aide", "a.i.d.e", "aide assistant"}:
                continue
            if query is None and (app_low in _CLOSE_ALL_PROTECTED_APPS or "antigravity" in app_low):
                continue

            exe_set, norm_set = _exe_candidates_for_app(app)
            matched_rows = [
                (pid, pname)
                for pid, pname, pnorm in running_procs
                if pname in exe_set or (pnorm and pnorm in norm_set)
            ]
            pids = [pid for pid, _ in matched_rows]
            is_foreground_gui = any(pname in _FOREGROUND_USER_EXES for _, pname in matched_rows)

            hwnds: list[int] = []
            for pid in pids:
                hwnds.extend(vis_by_pid.get(pid, []))

            # Match UWP ApplicationFrameHost windows and MSI-stub desktop windows (e.g. 'Word 2016' -> 'Document1 - Word')
            base_low = re.sub(r"\s+(?:20\d{2}|365|x\d{2})$", "", app_low).strip()
            app_names_for_title = {
                n for n in (app_low, base_low, *[a.lower() for a in app.aliases]) if len(n) >= 4
            }
            for uw in uwp_windows:
                t_low = uw["title"].lower()
                if any(t_low == an or t_low.startswith(an) or an in t_low for an in app_names_for_title):
                    hwnds.append(uw["hwnd"])
            if not pids and not hwnds:
                for vw in vis_windows:
                    if vw["pname"] in _BROWSER_OR_IDE_EXES or vw["pname"] == "applicationframehost.exe":
                        continue
                    t_low = vw["title"].lower()
                    if any(t_low == an or t_low.endswith(f" - {an}") or t_low.startswith(f"{an} ") for an in app_names_for_title):
                        hwnds.append(vw["hwnd"])
                        pids.append(vw["pid"])

            pids = list(dict.fromkeys(pids))
            hwnds = list(dict.fromkeys(hwnds))
            # "close all apps" (query is None) targets visible apps and known foreground GUI apps (skipping tray utilities)
            if query is None and not hwnds and not is_foreground_gui:
                continue
            if (pids or hwnds) and app_low not in seen_names:
                seen_names.add(app_low)
                matches.append({
                    "app": app,
                    "pids": pids,
                    "hwnds": hwnds,
                    "is_foreground": is_foreground_gui,
                    "exes": sorted(exe_set),
                })
        return matches

    def close_all_graceful(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Post WM_CLOSE to all target apps concurrently, then wait once for windows/PIDs to exit."""
        protected = _aide_protected_pids()
        vis_now = self._list_visible_windows(protected)
        vis_by_pid_now: dict[int, list[int]] = {}
        for w in vis_now:
            vis_by_pid_now.setdefault(w["pid"], []).append(w["hwnd"])

        prepared: list[dict[str, Any]] = []
        all_hwnds: list[int] = []
        for item in items:
            name = item["app"].name
            safe_pids: list[int] = []
            for pid in item.get("pids", []):
                if pid in protected:
                    continue
                try:
                    if psutil.Process(pid).name().lower() in PROTECTED_PROCESS_NAMES:
                        continue
                    safe_pids.append(pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            safe_pid_set = set(safe_pids)
            hwnds = list(dict.fromkeys([
                *[h for pid in safe_pids for h in vis_by_pid_now.get(pid, [])],
                *(item.get("hwnds") or []),
            ]))
            if not safe_pids and not hwnds:
                continue
            all_hwnds.extend(hwnds)
            prepared.append({
                "name": name,
                "safe_pids": safe_pids,
                "safe_pid_set": safe_pid_set,
                "hwnds": hwnds,
                "hwnd_set": set(hwnds),
                "wm_sent": len(hwnds),
            })

        if not prepared:
            return {"closed_names": [], "still_open_names": [], "still_force_items": []}

        _post_wm_close_hwnds(list(dict.fromkeys(all_hwnds)))

        deadline = time.time() + 1.5
        while time.time() < deadline:
            cur_vis = self._list_visible_windows(protected)
            all_done = True
            for entry in prepared:
                still_vis = any(
                    w["pid"] in entry["safe_pid_set"] or w["hwnd"] in entry["hwnd_set"]
                    for w in cur_vis
                )
                still_pids = any(psutil.pid_exists(pid) for pid in entry["safe_pids"])
                if not ((entry["wm_sent"] > 0 and not still_vis) or (not still_pids and not still_vis)):
                    all_done = False
                    break
            if all_done:
                break
            time.sleep(0.08)

        cur_vis = self._list_visible_windows(protected)
        closed_names: list[str] = []
        still_open_names: list[str] = []
        still_force_items: list[dict[str, Any]] = []
        for entry in prepared:
            still_vis = any(
                w["pid"] in entry["safe_pid_set"] or w["hwnd"] in entry["hwnd_set"]
                for w in cur_vis
            )
            rem_pids = [pid for pid in entry["safe_pids"] if psutil.pid_exists(pid)]
            if (entry["wm_sent"] > 0 and not still_vis) or (not rem_pids and not still_vis):
                closed_names.append(entry["name"])
            else:
                still_open_names.append(entry["name"])
                if rem_pids:
                    still_force_items.append({"app_name": entry["name"], "pids": rem_pids})

        self._audit.log_action(
            "close_all_apps",
            f"count={len(prepared)}",
            "allowed",
            f"closed={len(closed_names)} still_open={len(still_open_names)}",
        )
        return {
            "closed_names": closed_names,
            "still_open_names": still_open_names,
            "still_force_items": still_force_items,
        }

    def close_graceful(
        self,
        app_name: str,
        pids: list[int],
        hwnds: list[int] | None = None,
    ) -> dict[str, Any]:
        """Request graceful window close (WM_CLOSE). Wait briefly and verify windows/PIDs closed."""
        protected = _aide_protected_pids()
        safe_pids: list[int] = []
        for pid in pids:
            if pid in protected:
                continue
            try:
                p = psutil.Process(pid)
                if p.name().lower() in PROTECTED_PROCESS_NAMES:
                    continue
                safe_pids.append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        vis_now = self._list_visible_windows(protected)
        safe_pid_set = set(safe_pids)
        target_hwnds = list(dict.fromkeys([
            *[w["hwnd"] for w in vis_now if w["pid"] in safe_pid_set],
            *(hwnds or []),
        ]))

        if not safe_pids and not target_hwnds:
            return {"closed": True, "still_running": [], "message": f"{app_name} is already closed."}

        wm_sent = _post_wm_close_hwnds(target_hwnds)
        if wm_sent == 0 and not safe_pids:
            return {"closed": True, "still_running": [], "message": f"Closed {app_name}."}

        # Wait up to 2.0s for Chrome / Electron / UWP / Win32 apps to close their windows or exit
        deadline = time.time() + 2.0
        still_pids = list(safe_pids)
        still_vis: list[dict[str, Any]] = []
        target_hwnd_set = set(target_hwnds)

        while time.time() < deadline:
            still_pids = [pid for pid in safe_pids if psutil.pid_exists(pid)]
            cur_vis = self._list_visible_windows(protected)
            still_vis = [
                w for w in cur_vis if w["pid"] in safe_pid_set or w["hwnd"] in target_hwnd_set
            ]
            if not still_pids and not still_vis:
                break
            # If WM_CLOSE was sent and ALL visible windows of this app closed cleanly, consider it closed
            if wm_sent > 0 and not still_vis:
                break
            time.sleep(0.1)

        if (wm_sent > 0 and not still_vis) or (not still_pids and not still_vis):
            self._audit.log_action("close_app", app_name, "allowed", f"graceful WM_CLOSE ({wm_sent} windows)")
            return {"closed": True, "still_running": [], "message": f"Closed {app_name}."}

        if not still_pids and still_vis:
            # UWP frame window ignored WM_CLOSE
            self._audit.log_action("close_app", app_name, "allowed", "UWP window remained visible after WM_CLOSE")
            return {
                "closed": False,
                "still_running": [],
                "message": f"{app_name} is still open. Please close its window directly if it has unsaved work.",
            }

        reason = (
            f"{app_name} is still open (it may have unsaved changes). Say yes to force close it, or cancel."
            if wm_sent > 0
            else f"{app_name} is running in the background. Say yes to force close it, or cancel."
        )
        self._audit.log_action("close_app", app_name, "allowed", f"awaiting force-close confirm (remaining={len(still_pids)})")
        return {
            "closed": False,
            "still_running": still_pids,
            "message": reason,
        }

    def force_close(self, app_name: str, pids: list[int]) -> str:
        """Force-terminate non-protected PIDs ONLY after explicit user confirmation."""
        protected = _aide_protected_pids()
        killed = 0
        for pid in pids:
            if pid in protected:
                continue
            try:
                proc = psutil.Process(pid)
                if proc.name().lower() in PROTECTED_PROCESS_NAMES:
                    continue
                proc.terminate()
                killed += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self._audit.log_action("force_close_app", app_name, "confirmed", f"terminated={killed}")
        return f"Force closed {app_name}." if killed else f"{app_name} had already closed."
