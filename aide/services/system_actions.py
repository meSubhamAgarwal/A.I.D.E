"""Safe PC actions using PathGuard and AppIndex (no shell=True, read-only by default)."""

from __future__ import annotations

import datetime
import html
import os
import pathlib
import re
import subprocess
from typing import Any

from rapidfuzz import fuzz

from ..security.audit import AuditLogger
from ..security.path_safety import (
    READABLE_TEXT_EXTENSIONS,
    WRITABLE_DOC_EXTENSIONS,
    PathAccessError,
    PathGuard,
    _is_reparse_or_symlink,
)
from .app_index import AppIndex


def _strip_md_for_plain_text(text: str) -> str:
    """Convert lite markdown (**bold**, - bullets) into clean plain text suitable for Notepad/WhatsApp."""
    out: list[str] = []
    for raw_line in (text or "").splitlines():
        line = re.sub(r"\*\*([^*]+)\*\*", r"\1", raw_line.rstrip())
        stripped = line.lstrip()
        if stripped.startswith("- ") or stripped.startswith("* "):
            indent = line[: len(line) - len(stripped)]
            line = f"{indent}• {stripped[2:]}"
        elif stripped.startswith("#"):
            heading = re.sub(r"^#{1,6}\s*", "", stripped)
            line = heading.upper() if len(heading) <= 50 else heading
        out.append(line)
    return "\n".join(out).strip()


def format_cloud_result_as_document(
    *,
    title: str = "",
    query: str = "",
    spoken: str = "",
    blocks: list[dict[str, Any]] | None = None,
    ext: str = ".txt",
    assistant_name: str = "Jarvis",
) -> str:
    """Format a structured assistant reply (spoken + blocks) into a clean shareable .txt/.md/.html document."""
    fmt = (ext or ".txt").lower()
    asst = (assistant_name or "Jarvis").strip() or "Jarvis"
    clean_title = (title or query or f"{asst} Assistant Notes").strip().strip(".?!")[:100]
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    blks = list(blocks or [])

    if fmt == ".html":
        parts = [
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
            f"<title>{html.escape(clean_title)}</title>",
            "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:860px;margin:32px auto;padding:0 18px;line-height:1.55;color:#111;}"
            "h1{margin-bottom:4px} .meta{color:#555;font-size:13px;margin-bottom:24px}"
            "h2{margin-top:24px;border-bottom:1px solid #ddd;padding-bottom:4px}"
            "table{border-collapse:collapse;width:100%;margin:14px 0} th,td{border:1px solid #ccc;padding:8px 10px;text-align:left}"
            "th{background:#f3f5f8} .note{color:#555;font-size:13px}</style></head><body>",
            f"<h1>{html.escape(clean_title)}</h1>",
            f"<div class='meta'>Saved by {html.escape(asst)} • {html.escape(stamp)}</div>",
        ]
        if spoken:
            parts.append(f"<p><strong>Summary:</strong> {html.escape(spoken)}</p>")
        for b in blks:
            btype = b.get("type")
            btitle = str(b.get("title") or "").strip()
            if btitle:
                parts.append(f"<h2>{html.escape(btitle)}</h2>")
            if btype == "text":
                for para in str(b.get("markdown_lite") or "").splitlines():
                    p = para.strip()
                    if p:
                        parts.append(f"<p>{html.escape(re.sub(r'\*\*([^*]+)\*\*', r'\1', p))}</p>")
            elif btype == "table":
                cols = b.get("columns") or []
                rows = b.get("rows") or []
                parts.append("<table><thead><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in cols) + "</tr></thead><tbody>")
                for row in rows:
                    parts.append("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>")
                parts.append("</tbody></table>")
                if b.get("verdict"):
                    parts.append(f"<p><strong>Verdict:</strong> {html.escape(str(b['verdict']))}</p>")
                if b.get("note"):
                    parts.append(f"<p class='note'>{html.escape(str(b['note']))}</p>")
            elif btype == "chart":
                labels = b.get("labels") or []
                unit = f" {b['unit']}" if b.get("unit") else ""
                for s in b.get("series") or []:
                    parts.append(f"<p><strong>{html.escape(str(s.get('name', 'Series')))}:</strong></p><ul>")
                    for idx, lbl in enumerate(labels):
                        val = (s.get("values") or [0])[idx] if idx < len(s.get("values") or []) else ""
                        parts.append(f"<li>{html.escape(str(lbl))}: {html.escape(str(val))}{html.escape(unit)}</li>")
                    parts.append("</ul>")
        parts.append("</body></html>")
        return "\n".join(parts)

    lines: list[str] = []
    if fmt == ".md":
        lines.append(f"# {clean_title}")
        lines.append(f"_Saved by {asst} on {stamp}_")
        lines.append("")
        if spoken:
            lines.append(f"**Summary:** {spoken}")
            lines.append("")
        for b in blks:
            btype = b.get("type")
            btitle = str(b.get("title") or "").strip()
            if btitle:
                lines.append(f"## {btitle}")
            if btype == "text":
                lines.append(str(b.get("markdown_lite") or "").strip())
            elif btype == "table":
                cols = [str(c) for c in (b.get("columns") or [])]
                rows = b.get("rows") or []
                if cols:
                    lines.append("| " + " | ".join(cols) + " |")
                    lines.append("| " + " | ".join("---" for _ in cols) + " |")
                    for row in rows:
                        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
                if b.get("verdict"):
                    lines.append(f"\n**Verdict:** {b['verdict']}")
                if b.get("note"):
                    lines.append(f"\n_Note: {b['note']}_")
            elif btype == "chart":
                labels = b.get("labels") or []
                unit = f" {b['unit']}" if b.get("unit") else ""
                for s in b.get("series") or []:
                    lines.append(f"### {s.get('name', 'Series')}")
                    for idx, lbl in enumerate(labels):
                        val = (s.get("values") or [0])[idx] if idx < len(s.get("values") or []) else ""
                        lines.append(f"- {lbl}: {val}{unit}")
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    # Plain readable .txt (best for Notepad, mobile, WhatsApp, and sharing with family)
    lines.append(clean_title.upper())
    lines.append("=" * min(64, max(16, len(clean_title))))
    lines.append(f"Saved by {asst} • {stamp}")
    lines.append("")
    if spoken and not any(b.get("type") == "text" for b in blks):
        lines.append(spoken)
        lines.append("")
    elif spoken and blks:
        lines.append(f"Overview: {spoken}")
        lines.append("")

    for b in blks:
        btype = b.get("type")
        btitle = str(b.get("title") or "").strip()
        if btitle:
            lines.append(btitle)
            lines.append("-" * min(56, max(8, len(btitle))))
        if btype == "text":
            lines.append(_strip_md_for_plain_text(str(b.get("markdown_lite") or "")))
        elif btype == "table":
            cols = [str(c) for c in (b.get("columns") or [])]
            rows = [[str(cell) for cell in r] for r in (b.get("rows") or [])]
            if cols:
                widths = [len(c) for c in cols]
                for r in rows:
                    for i, cell in enumerate(r[: len(cols)]):
                        widths[i] = max(widths[i], min(34, len(cell)))
                hdr_line = " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols))
                lines.append(hdr_line)
                lines.append("-+-".join("-" * w for w in widths))
                for r in rows:
                    lines.append(" | ".join((r[i] if i < len(r) else "").ljust(widths[i]) for i in range(len(cols))))
            if b.get("verdict"):
                lines.append(f"Verdict: {b['verdict']}")
            if b.get("note"):
                lines.append(f"Note: {b['note']}")
        elif btype == "chart":
            labels = b.get("labels") or []
            unit = f" {b['unit']}" if b.get("unit") else ""
            for s in b.get("series") or []:
                lines.append(f"{s.get('name', 'Series')}:")
                for idx, lbl in enumerate(labels):
                    val = (s.get("values") or [0])[idx] if idx < len(s.get("values") or []) else ""
                    lines.append(f"  • {lbl}: {val}{unit}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


class SystemActions:
    """Executes allowlisted local actions with strict path safety and audit logging."""

    def __init__(
        self,
        app_index: AppIndex,
        path_guard: PathGuard,
        audit: AuditLogger,
    ) -> None:
        self._apps = app_index
        self._paths = path_guard
        self._audit = audit

    def get_datetime_info(self) -> dict[str, str]:
        now = datetime.datetime.now()
        return {
            "time": now.strftime("%I:%M %p").lstrip("0"),
            "time_24": now.strftime("%H:%M:%S"),
            "date": now.strftime("%A, %B %d, %Y").replace(" 0", " "),
            "day": now.strftime("%A"),
            "iso": now.isoformat(timespec="seconds"),
        }

    def tell_datetime(self) -> str:
        info = self.get_datetime_info()
        self._audit.log_action("datetime", "clock", "allowed", info["iso"])
        return f"It's {info['time']} on {info['date']}."

    def open_app(self, query: str) -> str:
        ok, msg, _ = self._apps.launch(query)
        if not ok:
            # Also check if user meant an allowed folder (e.g. "open downloads")
            folder = self._find_dir_by_name(query)
            if folder is not None:
                return self.open_folder(str(folder))
        return msg

    def _find_dir_by_name(self, name_or_path: str) -> pathlib.Path | None:
        raw = name_or_path.strip()
        if not raw:
            return None

        # Check explicit path first via PathGuard
        if ":" in raw or "\\" in raw or "/" in raw or raw.startswith("~"):
            resolved = self._paths.validate(raw, must_exist=True)
            if not resolved.is_dir():
                raise PathAccessError("Target is not a folder.")
            return resolved

        target_lower = raw.lower()
        for root in self._paths.allowed_roots:
            if root.name.lower() == target_lower and root.is_dir():
                return self._paths.validate(root, must_exist=True)

        # Shallow breadth-first search inside allowed_roots (skipping reparse points)
        candidates: list[tuple[pathlib.Path, float]] = []
        for root in self._paths.allowed_roots:
            if not root.exists():
                continue
            r_score = float(fuzz.WRatio(target_lower, root.name.lower()))
            if r_score >= 76.0:
                candidates.append((root, r_score + 4.0))
            for dirpath, dirnames, _ in os.walk(root):
                cur = pathlib.Path(dirpath)
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.startswith(".") and not _is_reparse_or_symlink(cur / d)
                ]
                try:
                    depth = len(cur.relative_to(root).parts)
                except ValueError:
                    dirnames[:] = []
                    continue
                if depth >= 3:
                    dirnames[:] = []
                    continue
                for d in dirnames:
                    dl = d.lower()
                    if dl == target_lower:
                        return self._paths.validate(cur / d, must_exist=True)
                    sc = float(fuzz.WRatio(target_lower, dl))
                    if sc >= 76.0:
                        candidates.append((cur / d, sc))
        if candidates:
            candidates.sort(key=lambda item: -item[1])
            return self._paths.validate(candidates[0][0], must_exist=True)
        return None

    def search_folders(self, query: str, limit: int = 3) -> list[tuple[pathlib.Path, float]]:
        """Fuzzy-match allowed folders and shallow subfolders via rapidfuzz."""
        q = query.strip().lower()
        if not q:
            return []
        results: list[tuple[pathlib.Path, float]] = []
        for root in self._paths.allowed_roots:
            if not root.exists():
                continue
            r_name = root.name.lower()
            sc = 100.0 if q == r_name else float(fuzz.WRatio(q, r_name))
            if sc >= 72.0:
                results.append((root, sc + 2.0))
            for dirpath, dirnames, _ in os.walk(root):
                cur = pathlib.Path(dirpath)
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.startswith(".") and not _is_reparse_or_symlink(cur / d)
                ]
                try:
                    depth = len(cur.relative_to(root).parts)
                except ValueError:
                    dirnames[:] = []
                    continue
                if depth >= 2:
                    dirnames[:] = []
                    continue
                for d in dirnames:
                    d_sc = 100.0 if q == d.lower() else float(fuzz.WRatio(q, d.lower()))
                    if d_sc >= 74.0:
                        try:
                            results.append((self._paths.validate(cur / d, must_exist=True), d_sc))
                        except PathAccessError:
                            pass
        results.sort(key=lambda item: -item[1])
        return results[:limit]

    def search_files(self, query: str, limit: int = 3) -> list[tuple[pathlib.Path, float]]:
        """Fuzzy-match readable files inside allowed_roots via rapidfuzz."""
        q = query.strip().lower()
        if not q:
            return []
        results: list[tuple[pathlib.Path, float]] = []
        for root in self._paths.allowed_roots:
            if not root.exists():
                continue
            for dirpath, dirnames, files in os.walk(root):
                cur = pathlib.Path(dirpath)
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.startswith(".") and not _is_reparse_or_symlink(cur / d)
                ]
                try:
                    if len(cur.relative_to(root).parts) >= 3:
                        dirnames[:] = []
                except ValueError:
                    dirnames[:] = []
                    continue
                for fname in files:
                    cand = cur / fname
                    if cand.suffix.lower() not in READABLE_TEXT_EXTENSIONS:
                        continue
                    if _is_reparse_or_symlink(cand):
                        continue
                    f_low = fname.lower()
                    s_low = cand.stem.lower()
                    if q in (f_low, s_low):
                        sc = 100.0
                    else:
                        sc = max(float(fuzz.WRatio(q, f_low)), float(fuzz.WRatio(q, s_low)))
                    if sc >= 72.0:
                        results.append((cand, sc))
        results.sort(key=lambda item: -item[1])
        return results[:limit]

    def open_folder(self, name_or_path: str) -> str:
        try:
            folder = self._find_dir_by_name(name_or_path)
        except PathAccessError as exc:
            return f"Blocked: {exc}"
        if folder is None:
            self._audit.log_action("open_folder", name_or_path, "blocked", "not found in allowed_roots")
            return f"I couldn't find '{name_or_path}' inside your allowed folders."

        subprocess.Popen(["explorer.exe", str(folder)], shell=False)
        self._audit.log_action("open_folder", str(folder), "allowed", "explorer")
        return f"Opening the {folder.name} folder."

    def list_folder(self, name_or_path: str | None = None) -> dict[str, Any]:
        """Return safe directory listing for the Files UI or voice command."""
        if not name_or_path:
            roots = [
                {"name": r.name or str(r), "path": str(r), "is_dir": True, "size": 0}
                for r in self._paths.allowed_roots
                if r.exists()
            ]
            return {"current": "", "items": roots, "roots": [str(r) for r in self._paths.allowed_roots]}

        folder = self._find_dir_by_name(name_or_path)
        if folder is None:
            raise PathAccessError(f"Folder '{name_or_path}' was not found in allowed folders.")

        items: list[dict[str, Any]] = []
        for entry in sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if entry.name.startswith(".") or _is_reparse_or_symlink(entry):
                continue
            try:
                self._paths.validate(entry, must_exist=True)
            except PathAccessError:
                continue
            is_dir = entry.is_dir()
            size = 0 if is_dir else entry.stat().st_size
            items.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "is_dir": is_dir,
                    "size": size,
                }
            )
            if len(items) >= 200:
                break

        self._audit.log_action("list_files", str(folder), "allowed", f"count={len(items)}")
        return {
            "current": str(folder),
            "items": items,
            "roots": [str(r) for r in self._paths.allowed_roots],
        }

    def list_files_text(self, name_or_path: str) -> str:
        try:
            res = self.list_folder(name_or_path)
        except PathAccessError as exc:
            return f"Blocked: {exc}"
        names = [i["name"] for i in res["items"][:15]]
        label = pathlib.Path(res["current"]).name if res["current"] else "allowed folders"
        if not names:
            return f"In {label}: nothing here."
        return f"In {label}: " + ", ".join(names)

    def read_file_by_query(self, name_or_path: str) -> tuple[str, str]:
        """Read a file safely by explicit path or filename search within allowed_roots.
        Returns (display_name, safe_text_content).
        """
        raw = name_or_path.strip()
        target: pathlib.Path | None = None
        if ":" in raw or "\\" in raw or "/" in raw or raw.startswith("~"):
            target = self._paths.validate(raw, must_exist=True)
        else:
            q = raw.lower()
            for root in self._paths.allowed_roots:
                if not root.exists():
                    continue
                for dirpath, dirnames, files in os.walk(root):
                    cur = pathlib.Path(dirpath)
                    dirnames[:] = [
                        d
                        for d in dirnames
                        if not d.startswith(".") and not _is_reparse_or_symlink(cur / d)
                    ]
                    try:
                        if len(cur.relative_to(root).parts) >= 3:
                            dirnames[:] = []
                    except ValueError:
                        dirnames[:] = []
                        continue
                    for fname in files:
                        cand = cur / fname
                        if q in (fname.lower(), cand.stem.lower()) and not _is_reparse_or_symlink(cand):
                            target = cand
                            break
                    if target is not None:
                        break
                if target is not None:
                    break

        if target is None:
            matches = self.search_files(raw, limit=1)
            if matches:
                target = matches[0][0]

        if target is None:
            raise PathAccessError(f"Could not find '{name_or_path}' inside your allowed folders.")

        text, truncated = self._paths.read_text_safe(target)
        if not text:
            return target.name, f"{target.name} is empty."
        if truncated:
            text += "\n... (truncated at read limit)"
        return target.name, text

    @staticmethod
    def _sanitize_doc_filename(title_or_name: str, default_ext: str = ".txt") -> str:
        raw = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", (title_or_name or "").strip())
        raw = re.sub(r"\s+", " ", raw).strip(" .")
        if not raw:
            raw = f"ORA_Note_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}"
        p = pathlib.Path(raw)
        ext = p.suffix.lower()
        if ext in WRITABLE_DOC_EXTENSIONS:
            stem = p.stem.strip(" .") or "ORA_Note"
            return f"{stem[:80].replace(' ', '_')}{ext}"
        use_ext = default_ext.lower() if default_ext.lower() in WRITABLE_DOC_EXTENSIONS else ".txt"
        return f"{raw[:80].replace(' ', '_')}{use_ext}"

    def resolve_save_folder(self, folder_name: str | None = None) -> pathlib.Path:
        """Resolve Desktop/Documents/Downloads or an allowed folder path safely via PathGuard."""
        raw = (folder_name or "").strip()
        if raw:
            found = self._find_dir_by_name(raw)
            if found is not None:
                return found
            raise PathAccessError(f"Folder '{raw}' was not found inside your allowed folders.")

        for pref in ("desktop", "documents", "downloads"):
            for root in self._paths.allowed_roots:
                if root.name.lower() == pref and root.is_dir():
                    return self._paths.validate(root, must_exist=True)
        for root in self._paths.allowed_roots:
            if root.is_dir():
                return self._paths.validate(root, must_exist=True)
        raise PathAccessError("No writable allowed folders exist.")

    def save_document(
        self,
        title_or_name: str,
        content: str,
        *,
        folder_name: str = "",
        ext: str = ".txt",
        overwrite: bool = False,
    ) -> pathlib.Path:
        """Create a document inside Desktop/Documents/allowed_roots without overwriting unrelated files."""
        folder = self.resolve_save_folder(folder_name)
        filename = self._sanitize_doc_filename(title_or_name, default_ext=ext)
        candidate = folder / filename
        if candidate.exists() and not overwrite:
            stem, suf = candidate.stem, candidate.suffix
            for idx in range(2, 100):
                alt = folder / f"{stem}_{idx}{suf}"
                if not alt.exists():
                    candidate = alt
                    break
        return self._paths.write_document_safe(candidate, content)

    def rename_file(
        self,
        source_query_or_path: str,
        new_name: str,
        *,
        folder_name: str = "",
    ) -> pathlib.Path:
        """Safely rename an allowed file while preserving its extension unless specified."""
        raw_src = (source_query_or_path or "").strip()
        if not raw_src:
            raise PathAccessError("Please specify which file you want to rename.")

        src: pathlib.Path | None = None
        if ":" in raw_src or "\\" in raw_src or "/" in raw_src or raw_src.startswith("~"):
            src = self._paths.validate(raw_src, must_exist=True)
        else:
            search_dirs: list[pathlib.Path] = []
            if folder_name:
                d = self._find_dir_by_name(folder_name)
                if d is not None:
                    search_dirs.append(d)
            if not search_dirs:
                search_dirs = [r for r in self._paths.allowed_roots if r.is_dir()]
            q = raw_src.lower()
            best: tuple[pathlib.Path, float] | None = None
            for d in search_dirs:
                for entry in d.iterdir():
                    if not entry.is_file() or entry.name.startswith(".") or _is_reparse_or_symlink(entry):
                        continue
                    en_low = entry.name.lower()
                    st_low = entry.stem.lower()
                    sc = 100.0 if q in (en_low, st_low) else max(float(fuzz.WRatio(q, en_low)), float(fuzz.WRatio(q, st_low)))
                    if sc >= 62.0 and (best is None or sc > best[1]):
                        best = (entry, sc)
            if best is not None:
                src = best[0]
            else:
                matches = self.search_files(raw_src, limit=1)
                if matches:
                    src = matches[0][0]
        if src is None:
            raise PathAccessError(f"Could not find '{source_query_or_path}' inside your allowed folders.")

        ext = src.suffix or ".txt"
        clean_new = self._sanitize_doc_filename(new_name, default_ext=ext)
        dst = src.parent / clean_new
        return self._paths.rename_document_safe(src, dst)

