"""Secret loader: reads from environment variables (.env) with OS keyring fallback."""

from __future__ import annotations

import os

import keyring

SERVICE_NAME = "AIDE"
GEMINI_API_KEY_NAME = "gemini_api_key"
GROQ_API_KEY_NAME = "groq_api_key"
EMAIL_ADDRESS_NAME = "aide_email_address"
EMAIL_PASSWORD_NAME = "aide_email_password"

_ENV_VAR_MAP: dict[str, str] = {
    GEMINI_API_KEY_NAME: "GEMINI_API_KEY",
    GROQ_API_KEY_NAME: "GROQ_API_KEY",
    EMAIL_ADDRESS_NAME: "AIDE_EMAIL_ADDRESS",
    EMAIL_PASSWORD_NAME: "AIDE_EMAIL_PASSWORD",
}


def _env_name_for(key: str) -> str:
    return _ENV_VAR_MAP.get(key, key.upper())


def set_secret(key: str, value: str) -> None:
    """Store a secret in Windows Credential Manager and active process environment."""
    if not key or not value:
        raise ValueError("Secret key and value must be non-empty.")
    keyring.set_password(SERVICE_NAME, key, value)
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        os.environ[_env_name_for(key)] = value


def get_secret(key: str) -> str | None:
    """Retrieve a secret from .env / environment variables first, falling back to keyring."""
    if not key:
        return None
    env_val = (os.environ.get(_env_name_for(key)) or "").strip()
    if env_val:
        return env_val
    return keyring.get_password(SERVICE_NAME, key)


def has_secret(key: str) -> bool:
    """Return True if a non-empty secret exists without exposing its value."""
    try:
        return bool((get_secret(key) or "").strip())
    except Exception:
        return False


def delete_secret(key: str) -> None:
    """Delete a secret from active environment and Windows Credential Manager if present."""
    if not key:
        return
    os.environ.pop(_env_name_for(key), None)
    try:
        keyring.delete_password(SERVICE_NAME, key)
    except keyring.errors.PasswordDeleteError:
        pass
