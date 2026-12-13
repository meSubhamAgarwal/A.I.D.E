"""Windows Start Menu (.lnk) application indexer and fuzzy matcher."""

from __future__ import annotations

import difflib
import json
import os
import pathlib
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz

from ..security.audit import AuditLogger

_SKIP_NAME_TOKENS = (
    "uninstall",
    "uninstaller",
    "remove",
    "repair",
    "readme",
    "documentation",
    "help",
    "release notes",
    "license",
    "changelog",
    "manual",
)

_BLOCKED_EXECUTABLES = {
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "wscript.exe",
    "cscript.exe",
    "mshta.exe",
    "rundll32.exe",
    "regsvr32.exe",
}

_BUILTIN_WINDOWS_ALIASES = {
    "calculator": ("calc.exe", ["calc", "calculator"]),
    "notepad": ("notepad.exe", ["notepad", "notes"]),
    "paint": ("mspaint.exe", ["paint", "mspaint"]),
    "snipping tool": ("snippingtool.exe", ["snipping tool", "snip", "screenshot"]),
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


@dataclass
class IndexedApp:
    app_id: str
    name: str
    launch_kind: str  # "lnk" | "exe"
    launch_path: str
    target_path: str
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.app_id,
            "name": self.name,
            "launch_kind": self.launch_kind,
            "target": self.target_path,
        }


class AppIndex:
    """Indexes Start Menu shortcuts (.lnk) and safe Windows built-ins without shell=True."""

    def __init__(self, cfg: dict[str, Any], audit: AuditLogger) -> None:
        self._cfg = cfg
        self._audit = audit
        self._lock = threading.Lock()
        self._apps: list[IndexedApp] = []
        self._version = 0
        self.rebuild()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @staticmethod
    def _start_menu_dirs() -> list[pathlib.Path]:
        dirs: list[pathlib.Path] = []
        prog_data = os.environ.get("ProgramData", r"C:\ProgramData")
        appdata = os.environ.get("APPDATA", "")
        for base in (prog_data, appdata):
            if base:
                p = pathlib.Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                if p.exists():
                    dirs.append(p)
        return dirs

    def rebuild(self) -> int:
        """Scan Start Menu .lnk shortcuts and safe built-ins."""
        found: dict[str, IndexedApp] = {}

        # 1. Safe Windows built-in utilities (resolved via System32 / PATH, never shell=True)
        for display, (exe_name, aliases) in _BUILTIN_WINDOWS_ALIASES.items():
            resolved = shutil.which(exe_name)
            if resolved:
                app_id = _norm(display).replace(" ", "_")
                found[display.lower()] = IndexedApp(
                    app_id=app_id,
                    name=display.title(),
                    launch_kind="exe",
                    launch_path=resolved,
                    target_path=resolved,
                    aliases=[_norm(a) for a in aliases],
                )

        # 2. Optional safe aliases from config.toml [apps] (only resolved executables, no raw shell strings)
        for alias, cmd in (self._cfg.get("apps") or {}).items():
            if not isinstance(cmd, str):
                continue
            cmd_clean = cmd.strip()
            if not cmd_clean or ":" in cmd_clean or " " in cmd_clean:
                continue
            exe = shutil.which(cmd_clean)
            if exe and pathlib.Path(exe).name.lower() not in _BLOCKED_EXECUTABLES:
                key = alias.strip().lower()
                if key not in found:
                    found[key] = IndexedApp(
                        app_id=_norm(alias).replace(" ", "_"),
                        name=alias.strip().title(),
                        launch_kind="exe",
                        launch_path=exe,
                        target_path=exe,
                        aliases=[_norm(alias)],
                    )

        # 3. Start Menu .lnk shortcuts resolved via WScript.Shell
        import gc

        shell = None
        coinit = False
        try:
            import pythoncom  # type: ignore
            import win32com.client  # type: ignore

            pythoncom.CoInitialize()
            coinit = True
            shell = win32com.client.Dispatch("WScript.Shell")
        except Exception:
            shell = None

        try:
            for menu_dir in self._start_menu_dirs():
                for lnk in menu_dir.rglob("*.lnk"):
                    stem_lower = lnk.stem.lower()
                    if any(tok in stem_lower for tok in _SKIP_NAME_TOKENS):
                        continue
                    target = ""
                    sc = None
                    if shell is not None:
                        try:
                            sc = shell.CreateShortCut(str(lnk))
                            target = str(sc.Targetpath or "").strip()
                        except Exception:
                            target = ""
                        finally:
                            sc = None
                    if target:
                        t_name = pathlib.Path(target).name.lower()
                        if t_name in _BLOCKED_EXECUTABLES:
                            continue
                    clean_name = lnk.stem.strip()
                    key = clean_name.lower()
                    aliases = [_norm(clean_name)]
                    # Add alias without vendor prefix like "Google Chrome" -> "chrome"
                    words = _norm(clean_name).split()
                    if len(words) >= 2 and words[0] in {"google", "microsoft", "adobe", "mozilla"}:
                        aliases.append(" ".join(words[1:]))
                    if key not in found:
                        found[key] = IndexedApp(
                            app_id=f"lnk_{_norm(clean_name).replace(' ', '_')}",
                            name=clean_name,
                            launch_kind="lnk",
                            launch_path=str(lnk),
                            target_path=target or str(lnk),
                            aliases=list(dict.fromkeys(aliases)),
                        )
        finally:
            shell = None
            gc.collect()
            if coinit:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

        # 4. Windows 11 Start Apps / Microsoft Store / UWP apps (WhatsApp, Microsoft Store, Quick Share, etc.)
        for name, app_id in self._scan_start_apps():
            clean_name = name.strip()
            stem_lower = clean_name.lower()
            if not clean_name or stem_lower in {"aide", "a.i.d.e", "aide assistant"}:
                continue
            if any(tok in stem_lower for tok in _SKIP_NAME_TOKENS):
                continue
            if stem_lower in found:
                continue
            aliases = [_norm(clean_name)]
            words = _norm(clean_name).split()
            if len(words) >= 2 and words[0] in {"google", "microsoft", "adobe", "mozilla"}:
                aliases.append(" ".join(words[1:]))
            pkg_prefix = app_id.split("!", 1)[0].split("_", 1)[0]
            if pkg_prefix and len(pkg_prefix) >= 3 and not pkg_prefix[0].isdigit():
                norm_pkg = _norm(pkg_prefix)
                if norm_pkg:
                    aliases.append(norm_pkg)
            found[stem_lower] = IndexedApp(
                app_id=f"uwp_{_norm(clean_name).replace(' ', '_')}",
                name=clean_name,
                launch_kind="uwp",
                launch_path=app_id,
                target_path=app_id,
                aliases=list(dict.fromkeys(a for a in aliases if a)),
            )

        apps_sorted = sorted(found.values(), key=lambda a: a.name.lower())
        with self._lock:
            self._apps = apps_sorted
            self._version += 1
        self._audit.log_action("app_index", "start_menu", "allowed", f"indexed={len(apps_sorted)}")
        return len(apps_sorted)

    @staticmethod
    def _scan_start_apps() -> list[tuple[str, str]]:
        """Query local Windows Start Apps (including Store/UWP/MSIX apps) without shell=True."""
        if os.name != "nt":
            return []
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Get-StartApps | ConvertTo-Json -Compress",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=6,
                shell=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []
            raw = json.loads(proc.stdout)
            if isinstance(raw, dict):
                raw = [raw]
            if not isinstance(raw, list):
                return []
            out: list[tuple[str, str]] = []
            for row in raw:
                if isinstance(row, dict):
                    nm = str(row.get("Name") or "").strip()
                    aid = str(row.get("AppID") or "").strip()
                    if nm and aid:
                        out.append((nm, aid))
            return out
        except Exception:
            return []

    def list_apps(self) -> list[dict[str, Any]]:
        with self._lock:
            return [a.to_dict() for a in self._apps]

    def search_candidates(self, query: str, limit: int = 4) -> list[tuple[IndexedApp, float]]:
        """Return fuzzy-matched apps sorted by score (0..100) using rapidfuzz."""
        q = _norm(query)
        if not q:
            return []
        with self._lock:
            apps = list(self._apps)

        scored: list[tuple[IndexedApp, float]] = []
        for app in apps:
            candidates = [_norm(app.name), *app.aliases]
            best_for_app = 0.0
            for cand in candidates:
                if not cand:
                    continue
                if q == cand:
                    score = 100.0
                elif cand.startswith(q) or q in cand.split():
                    score = 92.0 + min(6.0, len(q) / max(len(cand), 1) * 6.0)
                else:
                    score = max(
                        float(fuzz.WRatio(q, cand)),
                        float(fuzz.token_set_ratio(q, cand)) * 0.96,
                    )
                if score > best_for_app:
                    best_for_app = score
            if best_for_app >= 68.0:
                scored.append((app, round(best_for_app, 1)))

        scored.sort(key=lambda item: (-item[1], item[0].name.lower()))
        return scored[: max(1, limit)]

    def match(self, query: str) -> IndexedApp | None:
        """Fuzzy-match a spoken or typed application name against the Start Menu index."""
        cands = self.search_candidates(query, limit=1)
        return cands[0][0] if cands else None

    def launch(self, query: str) -> tuple[bool, str, IndexedApp | None]:
        """Launch an indexed application without shell=True."""
        app = self.match(query)
        if not app:
            self._audit.log_action("launch_app", query, "blocked", "not in Start Menu index")
            return False, f"I couldn't find '{query}' in your indexed Start Menu apps.", None

        try:
            popen_kw: dict[str, Any] = {"shell": False}
            if os.name == "nt":
                popen_kw["creationflags"] = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                )
                popen_kw["close_fds"] = True
            if app.launch_kind == "lnk":
                os.startfile(app.launch_path)
            elif app.launch_kind == "uwp":
                subprocess.Popen(
                    ["explorer.exe", f"shell:AppsFolder\\{app.launch_path}"],
                    **popen_kw,
                )
            else:
                subprocess.Popen([app.launch_path], **popen_kw)
            self._audit.log_action("launch_app", app.name, "allowed", app.launch_path)
            return True, f"Opening {app.name}.", app
        except Exception as exc:
            self._audit.log_action("launch_app", app.name, "error", str(exc))
            return False, f"Could not open {app.name}: {exc}", app
