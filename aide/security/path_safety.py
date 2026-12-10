"""Strict filesystem path safety: allowlisted roots, symlink/junction detection, and sensitive denylists."""

from __future__ import annotations

import os
import pathlib
import stat
from typing import Iterable

from .audit import AuditLogger

# Windows FILE_ATTRIBUTE_REPARSE_POINT (covers symlinks and NTFS junctions)
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

READABLE_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".log",
    ".py",
    ".toml",
    ".yaml",
    ".yml",
    ".ini",
    ".ics",
}

WRITABLE_DOC_EXTENSIONS = {".txt", ".md", ".html", ".csv"}
MAX_WRITE_BYTES = 262144

SENSITIVE_DIR_NAMES = {
    "appdata",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    "password",
    "passwords",
    "keepass",
    "bitwarden",
    "1password",
    "lastpass",
    ".password-store",
}

SENSITIVE_PATH_SEGMENTS = (
    ("google", "chrome", "user data"),
    ("microsoft", "edge", "user data"),
    ("mozilla", "firefox", "profiles"),
    ("bravesoftware", "brave-browser", "user data"),
    ("opera software",),
)


class PathAccessError(PermissionError):
    """Raised when a file or folder path fails AIDE's path safety checks."""


def _is_reparse_or_symlink(path: pathlib.Path) -> bool:
    """Return True if path itself is a symlink or Windows reparse point (NTFS junction)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _has_sensitive_segment(path: pathlib.Path, internal_dirs: Iterable[pathlib.Path]) -> str | None:
    parts_lower = [p.lower() for p in path.parts]
    for seg in parts_lower:
        if seg in SENSITIVE_DIR_NAMES:
            return f"sensitive directory '{seg}'"
    for seq in SENSITIVE_PATH_SEGMENTS:
        n = len(seq)
        for i in range(len(parts_lower) - n + 1):
            if tuple(parts_lower[i : i + n]) == seq:
                return f"browser profile path '{'/'.join(seq)}'"
    resolved = path.resolve(strict=False)
    for internal in internal_dirs:
        if resolved == internal or internal in resolved.parents:
            return "AIDE internal storage"
    return None


class PathGuard:
    """Validates every folder and file access against allowed_roots and security denylists."""

    def __init__(
        self,
        allowed_roots: Iterable[str | pathlib.Path],
        audit: AuditLogger,
        internal_dirs: Iterable[pathlib.Path] = (),
        max_read_bytes: int = 65536,
    ) -> None:
        self._audit = audit
        self._max_read_bytes = max(1024, int(max_read_bytes))
        self._internal_dirs = [pathlib.Path(p).resolve(strict=False) for p in internal_dirs]
        self._roots: list[pathlib.Path] = []
        self.set_allowed_roots(allowed_roots)

    @property
    def allowed_roots(self) -> list[pathlib.Path]:
        return list(self._roots)

    @property
    def max_read_bytes(self) -> int:
        return self._max_read_bytes

    def set_allowed_roots(self, allowed_roots: Iterable[str | pathlib.Path]) -> None:
        cleaned: list[pathlib.Path] = []
        for raw in allowed_roots:
            p = pathlib.Path(str(raw)).expanduser()
            try:
                resolved = p.resolve(strict=False)
            except OSError:
                continue
            if _has_sensitive_segment(resolved, self._internal_dirs):
                self._audit.log_action(
                    "path_config",
                    str(resolved),
                    "blocked",
                    "Refused sensitive root in allowed_roots",
                )
                continue
            cleaned.append(resolved)
        self._roots = cleaned

    def _validate_raw_string(self, raw_path: str) -> None:
        if not raw_path or not isinstance(raw_path, str):
            raise PathAccessError("Empty path.")
        if "\x00" in raw_path:
            raise PathAccessError("Null byte in path.")
        if raw_path.startswith("\\\\") or raw_path.startswith("//"):
            raise PathAccessError("UNC and device paths are not allowed.")
        # Block Windows Alternate Data Streams (ignore drive letter colon like C:\)
        tail = raw_path[2:] if len(raw_path) >= 2 and raw_path[1] == ":" else raw_path
        if ":" in tail:
            raise PathAccessError("Alternate data streams are not allowed.")
        # Block explicit '..' traversal components
        parts = raw_path.replace("\\", "/").split("/")
        if ".." in parts:
            raise PathAccessError("Path traversal ('..') is not allowed.")

    def validate(self, candidate: str | pathlib.Path, must_exist: bool = True) -> pathlib.Path:
        """Validate a path against allowed_roots, symlink/junction escapes, and sensitive denylists."""
        raw_str = str(candidate)
        try:
            self._validate_raw_string(raw_str)
            p = pathlib.Path(raw_str).expanduser()
            if not p.is_absolute():
                raise PathAccessError("Relative path without an allowed root is not permitted.")

            # Check every component from root down for symlinks or Windows NTFS junctions
            accum = pathlib.Path(p.anchor) if p.anchor else pathlib.Path("/")
            for part in p.parts[1:] if p.anchor else p.parts:
                accum = accum / part
                if accum.exists() or os.path.lexists(accum):
                    if _is_reparse_or_symlink(accum):
                        raise PathAccessError(
                            f"Symlink or junction point blocked: {accum}"
                        )

            resolved = pathlib.Path(os.path.realpath(p))

            # Ensure resolved target lies inside one of the configured allowed_roots
            matched_root: pathlib.Path | None = None
            for root in self._roots:
                if resolved == root or root in resolved.parents:
                    matched_root = root
                    break
            if matched_root is None:
                raise PathAccessError(
                    f"Path '{resolved}' is outside your allowed folders."
                )

            # Re-verify sensitive segments on the final resolved path
            reason = _has_sensitive_segment(resolved, self._internal_dirs)
            if reason:
                raise PathAccessError(f"Access denied ({reason}).")

            if must_exist and not resolved.exists():
                raise PathAccessError(f"Path does not exist: {resolved}")

            return resolved
        except PathAccessError as exc:
            self._audit.log_action("path_check", raw_str, "blocked", str(exc))
            raise

    def resolve_inside_root(self, root: pathlib.Path, relative: str) -> pathlib.Path:
        """Safely join a relative path beneath a known allowed root."""
        self._validate_raw_string(relative)
        rel_path = pathlib.Path(relative)
        if rel_path.is_absolute():
            raise PathAccessError("Expected a relative path inside the root.")
        return self.validate(root / rel_path, must_exist=True)

    def read_text_safe(self, path: str | pathlib.Path) -> tuple[str, bool]:
        """Read a text file safely with extension and size limits. Returns (text, truncated)."""
        resolved = self.validate(path, must_exist=True)
        if not resolved.is_file():
            raise PathAccessError(f"Not a file: {resolved.name}")
        if resolved.suffix.lower() not in READABLE_TEXT_EXTENSIONS:
            raise PathAccessError(
                f"File type '{resolved.suffix or '(none)'}' is not in the read-only text allowlist."
            )
        size = resolved.stat().st_size
        truncated = size > self._max_read_bytes
        with open(resolved, "rb") as f:
            raw = f.read(self._max_read_bytes)
        text = raw.decode("utf-8", errors="replace").strip()
        self._audit.log_action(
            "read_file",
            str(resolved),
            "allowed",
            f"bytes={len(raw)} truncated={truncated}",
        )
        return text, truncated

    def _write_validated_text(
        self,
        path: str | pathlib.Path,
        content: str,
        *,
        allowed_exts: set[str],
        max_bytes: int,
        audit_action: str,
        audit_status: str,
    ) -> pathlib.Path:
        """Write UTF-8 text inside allowed_roots after strict parent, extension, size, and symlink checks."""
        raw_str = str(path)
        self._validate_raw_string(raw_str)
        target = pathlib.Path(raw_str).expanduser()
        ext = target.suffix.lower()
        if ext not in allowed_exts:
            allowed_list = ", ".join(sorted(allowed_exts))
            raise PathAccessError(f"Unsupported file extension '{ext or '(none)'}'. Allowed: {allowed_list}")
        raw_bytes = (content or "").encode("utf-8")
        if len(raw_bytes) > max_bytes:
            raise PathAccessError(f"Document exceeds maximum allowed size ({len(raw_bytes)} > {max_bytes} bytes).")
        parent = self.validate(target.parent, must_exist=True)
        if not parent.is_dir():
            raise PathAccessError("Destination parent is not a directory.")
        final_target = parent / target.name
        if final_target.exists() and _is_reparse_or_symlink(final_target):
            raise PathAccessError("Refusing to write through a symlink or junction.")
        validated = self.validate(final_target, must_exist=False)
        validated.write_text(content, encoding="utf-8")
        self._audit.log_action(
            audit_action,
            str(validated),
            audit_status,
            f"bytes={len(raw_bytes)}",
        )
        return validated

    def write_ics_safe(self, path: str | pathlib.Path, content: str) -> pathlib.Path:
        """Write an .ics calendar export inside allowed_roots after validating target and parent."""
        return self._write_validated_text(
            path,
            content,
            allowed_exts={".ics"},
            max_bytes=MAX_WRITE_BYTES,
            audit_action="export_ics",
            audit_status="confirmed",
        )

    def write_document_safe(self, path: str | pathlib.Path, content: str) -> pathlib.Path:
        """Write a shareable text/markdown/html/csv document inside allowed_roots."""
        return self._write_validated_text(
            path,
            content,
            allowed_exts=WRITABLE_DOC_EXTENSIONS,
            max_bytes=MAX_WRITE_BYTES,
            audit_action="write_document",
            audit_status="allowed",
        )

    def rename_document_safe(self, src_path: str | pathlib.Path, dst_path: str | pathlib.Path) -> pathlib.Path:
        """Safely rename a file inside allowed_roots without symlinks, traversal, or overwriting existing files."""
        src = self.validate(src_path, must_exist=True)
        if not src.is_file():
            raise PathAccessError(f"Not a file: {src.name}")
        allowed_exts = WRITABLE_DOC_EXTENSIONS | READABLE_TEXT_EXTENSIONS
        raw_dst = str(dst_path)
        self._validate_raw_string(raw_dst)
        dst_p = pathlib.Path(raw_dst).expanduser()
        if dst_p.suffix.lower() not in allowed_exts:
            raise PathAccessError(
                f"Unsupported file extension '{dst_p.suffix or '(none)'}' for rename."
            )
        parent = self.validate(dst_p.parent, must_exist=True)
        if not parent.is_dir():
            raise PathAccessError("Destination parent is not a directory.")
        final_dst = parent / dst_p.name
        if final_dst.exists():
            if _is_reparse_or_symlink(final_dst):
                raise PathAccessError("Refusing to rename over a symlink or junction.")
            if final_dst.resolve(strict=False) != src.resolve(strict=False):
                raise PathAccessError(f"A file named '{final_dst.name}' already exists in {parent.name}.")
            return src
        validated_dst = self.validate(final_dst, must_exist=False)
        src.rename(validated_dst)
        self._audit.log_action("rename_document", f"{src.name} -> {validated_dst}", "allowed", "")
        return validated_dst

