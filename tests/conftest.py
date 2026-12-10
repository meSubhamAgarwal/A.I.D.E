"""Shared pytest fixtures isolating voice.log from production data/voice.log."""

from __future__ import annotations

import pathlib

import pytest

from aide import config


@pytest.fixture(autouse=True)
def _isolate_voice_log(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    monkeypatch.setattr(config, "VOICE_LOG_PATH", tmp_path / "voice.log")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
