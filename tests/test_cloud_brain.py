"""Unit and integration tests for Cloud Brain v1."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from aide import config
from aide.services.cloud_llm import (
    GEMINI_HOST,
    CloudConfigError,
    CloudInvalidJsonError,
    GeminiProvider,
    GroqProvider,
    _build_gemini_request,
    create_cloud_provider,
)


def test_cloud_config_defaults_and_provider_construction() -> None:
    cfg = config.load()
    cloud = cfg["cloud"]
    assert cloud["enabled"] is False
    assert cloud["provider"] == "gemini"
    assert cloud["model"] == "gemini-3.8-flash"
    assert cloud["timeout_sec"] == 20
    assert cloud["daily_request_cap"] == 200
    assert cloud["max_output_tokens"] == 2048
    assert cloud["user_title"] == "sir"
    assert cloud["humor"] == "dry"

    req, nbytes = _build_gemini_request(
        model="gemini-2.5-flash",
        api_key="test-secret-xyz",
        system="Be concise.",
        messages=[
            {"role": "user", "text": "Hi"},
            {"role": "assistant", "text": "Hello, boss."},
            {"role": "user", "text": "Compare V10 and V12"},
        ],
        schema={"type": "object", "properties": {"spoken": {"type": "string"}}, "required": ["spoken"]},
        max_output_tokens=700,
    )
    assert req.full_url == f"https://{GEMINI_HOST}/v1beta/models/gemini-2.5-flash:generateContent"
    # API key must travel in header, never in URL
    assert "test-secret-xyz" not in req.full_url
    assert req.get_header("X-goog-api-key") == "test-secret-xyz"
    assert nbytes > 0
    body = json.loads(req.data.decode("utf-8"))
    assert body["systemInstruction"]["parts"][0]["text"] == "Be concise."
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["maxOutputTokens"] == 700
    assert "responseJsonSchema" in body["generationConfig"]

    # Fake urlopen returns valid JSON envelope
    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.close()

    def fake_urlopen(_req, timeout=12):
        payload = {
            "candidates": [
                {"content": {"parts": [{"text": json.dumps({"spoken": "Ready, boss.", "blocks": []})}]}}
            ]
        }
        return FakeResp(json.dumps(payload).encode("utf-8"))

    cfg_ready = config.load()
    cfg_ready["cloud"]["model"] = "gemini-2.5-flash"
    prov = create_cloud_provider(cfg_ready, api_key="test-secret-xyz", urlopen_fn=fake_urlopen)
    out = prov.generate("sys", [{"role": "user", "text": "test"}], None)
    assert out == {"spoken": "Ready, boss.", "blocks": []}
    assert prov.last_io_bytes[0] > 0 and prov.last_io_bytes[1] > 0

    # Groq stub stays disabled
    groq = GroqProvider()
    with pytest.raises(CloudConfigError):
        groq.generate("sys", [{"role": "user", "text": "hi"}], None)

    # Empty model raises CloudConfigError without leaking key
    bad = GeminiProvider(model="", api_key="test-secret-xyz", urlopen_fn=fake_urlopen)
    with pytest.raises(CloudConfigError) as exc_info:
        bad.generate("sys", [{"role": "user", "text": "hi"}], None)
    assert "test-secret-xyz" not in str(exc_info.value)

    # Invalid JSON from model raises CloudInvalidJsonError carrying raw_text
    def bad_json_urlopen(_req, timeout=12):
        payload = {"candidates": [{"content": {"parts": [{"text": "not-json response"}]}}]}
        return FakeResp(json.dumps(payload).encode("utf-8"))

    bad_prov = GeminiProvider(model="gemini-2.5-flash", api_key="test-secret-xyz", urlopen_fn=bad_json_urlopen)
    with pytest.raises(CloudInvalidJsonError) as jexc:
        bad_prov.generate("sys", [{"role": "user", "text": "hi"}], None)
    assert jexc.value.raw_text == "not-json response"


def test_cloud_key_keyring_handling_and_zero_leakage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import keyring as kr
    from aide.app import AideBridge

    store: dict[tuple[str, str], str] = {}

    def fake_set(svc: str, name: str, val: str) -> None:
        store[(svc, name)] = val

    def fake_get(svc: str, name: str) -> str | None:
        return store.get((svc, name))

    def fake_del(svc: str, name: str) -> None:
        if (svc, name) not in store:
            raise kr.errors.PasswordDeleteError("missing")
        del store[(svc, name)]

    monkeypatch.setattr(kr, "set_password", fake_set)
    monkeypatch.setattr(kr, "get_password", fake_get)
    monkeypatch.setattr(kr, "delete_password", fake_del)
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")

    bridge = AideBridge()
    try:
        assert bridge.poll_live_state()["settings"]["cloud_key_saved"] is False
        secret = "test-dummy-cloud-key-987654321"
        res = bridge.set_cloud_key(secret)
        assert res["ok"] is True
        assert res["cloud_key_saved"] is True
        assert res["status_text"] == "key saved: yes"
        assert store[("AIDE", "gemini_api_key")] == secret

        # Secret must NEVER appear in return payload, poll_live_state, audit rows, or settings.json
        snap = bridge.get_snapshot()
        polled = bridge.poll_live_state()
        assert polled["settings"]["cloud_key_saved"] is True
        audit_rows = bridge.audit.recent(50)
        dumped = json.dumps({"res": res, "snap": snap, "polled": polled, "audit": audit_rows})
        assert secret not in dumped

        bridge.set_setting("cloud_model", "gemini-2.5-flash")
        bridge.set_setting("gemini_api_key", secret)  # must be blocked
        settings_txt = (tmp_path / "settings.json").read_text(encoding="utf-8")
        assert secret not in settings_txt
        assert "gemini_api_key" not in settings_txt

        clr = bridge.clear_cloud_key()
        assert clr["cloud_key_saved"] is False
        assert clr["status_text"] == "key saved: no"
        assert bridge.poll_live_state()["settings"]["cloud_key_saved"] is False
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_network_guard_allows_only_provider_443_inflight_when_enabled_online(tmp_path: Any) -> None:
    import socket
    from aide.security.audit import AuditLogger
    from aide.security.network_guard import NetworkBlockedError, NetworkGuard

    audit = AuditLogger(tmp_path / "audit.db")
    guard = NetworkGuard(
        audit=audit,
        offline_mode=True,
        cloud_enabled=False,
        cloud_host=GEMINI_HOST,
    )
    try:
        # 1. Closed by default even if in-flight scope entered while offline or disabled
        assert guard.check_target(GEMINI_HOST, 443)[0] is False
        with guard.cloud_request_scope(GEMINI_HOST):
            assert guard.check_target(GEMINI_HOST, 443)[0] is False
            guard.set_offline_mode(False)
            # Still blocked because cloud_enabled=False
            assert guard.check_target(GEMINI_HOST, 443)[0] is False

        # 2. Outside in-flight scope, blocked even when online + cloud_enabled=True
        guard.set_cloud_enabled(True, GEMINI_HOST)
        assert guard.check_target(GEMINI_HOST, 443)[0] is False

        # 3. Inside in-flight scope + online + cloud_enabled=True -> ONLY provider host over 443 allowed
        with guard.cloud_request_scope(GEMINI_HOST):
            assert guard.check_target(GEMINI_HOST, 443) == (True, "cloud_llm_https")
            assert guard.check_target(GEMINI_HOST, 80)[0] is False
            assert guard.check_target("api.openai.com", 443)[0] is False
            assert guard.check_target("api.groq.com", 443)[0] is False
            assert guard.check_target("example.com", 443)[0] is False

            # Turning off cloud mid-scope immediately closes allowance
            guard.set_cloud_enabled(False)
            assert guard.check_target(GEMINI_HOST, 443)[0] is False

            guard.set_cloud_enabled(True, GEMINI_HOST)
            guard.set_offline_mode(True)
            assert guard.check_target(GEMINI_HOST, 443)[0] is False

        # 4. Scope exited -> blocked again even if online + cloud enabled; socket.getaddrinfo raises NetworkBlockedError
        guard.set_offline_mode(False)
        assert guard.check_target(GEMINI_HOST, 443)[0] is False
        guard.install()
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo("example.com", 443)
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo(GEMINI_HOST, 443)
    finally:
        guard.uninstall()
        audit.close()


def test_persona_prompt_builder_rules_and_humor_variants() -> None:
    from aide.services.persona import build_system_prompt, build_system_prompt_from_cfg

    p_dry = build_system_prompt(user_title="sir", humor="dry")
    p_light = build_system_prompt(user_title="sir", humor="light")
    p_off = build_system_prompt(user_title="chief", humor="off")

    assert "Jarvis" in p_dry
    assert "'sir'" in p_dry
    assert "'chief'" in p_off
    assert "Jarvis-style" in p_dry
    assert "NEVER create a `text` block" in p_dry
    assert "Current date:" in p_dry
    assert "at most once in the entire reply" in p_dry
    assert "exact age in years" in p_dry
    assert "Never be sycophantic" in p_dry
    assert "Never claim to have launched apps" in p_dry
    assert "NEVER invent statistics" in p_dry
    assert "MAXIMUM of 2 short" in p_dry
    assert p_dry != p_light
    assert p_light != p_off
    assert "ZERO jokes" in p_off

    cfg = config.load()
    cfg["cloud"]["user_title"] = "boss"
    cfg["cloud"]["humor"] = "off"
    p_cfg = build_system_prompt_from_cfg(cfg)
    assert "'boss'" in p_cfg and "ZERO jokes" in p_cfg


def test_local_instant_presence_greetings_never_call_cloud(tmp_path: Any) -> None:
    from aide.brain import Brain
    from aide.security.audit import AuditLogger
    from aide.security.path_safety import PathGuard
    from aide.services.app_index import AppIndex
    from aide.services.comms import CommsEngine
    from aide.services.system_actions import SystemActions

    cfg = config.load()
    cfg["cloud"]["enabled"] = True
    cfg["cloud"]["user_title"] = "boss"
    comms = CommsEngine(cfg)

    for key in ("im_home", "im_back", "good_morning", "thanks", "good_night", "how_are_you"):
        variants = {comms.render_presence(key) for _ in range(12)}
        assert len(variants) >= 2
        assert all("boss" in v.lower() for v in variants)

    audit = AuditLogger(tmp_path / "audit.db")
    guard = PathGuard([tmp_path], audit=audit)
    brain = Brain(cfg, SystemActions(AppIndex(cfg, audit), guard, audit), audit)
    try:
        # Ensure _ask_ollama / any future cloud hook is never invoked for presence/greeting phrases
        brain._ask_ollama = lambda _t: (_ for _ in ()).throw(AssertionError("LLM must not be called"))  # type: ignore[method-assign]
        for phrase in ("I'm home", "I'm back", "good morning", "thanks", "good night", "how are you"):
            reply = brain.handle(phrase)
            assert "boss" in reply.lower()
            assert "didn't catch that" not in reply.lower()
    finally:
        audit.close()


def test_structured_validator_and_repair_flow() -> None:
    import math
    from aide.services.cloud_llm import CloudProvider
    from aide.services.cloud_schema import (
        CloudSchemaError,
        generate_validated_cloud_response,
        validate_cloud_payload,
    )

    valid = {
        "spoken": "The Pacific holds roughly 165 million square kilometers.",
        "blocks": [
            {"type": "text", "title": "Summary", "markdown_lite": "Overview:\n- **Pacific**: Largest\n- **Atlantic**: Second"},
            {
                "type": "table",
                "title": "Engine Comparison",
                "columns": ["Metric", "V10", "V12"],
                "rows": [["Cylinders", 10, 12], ["Balance", "Good", "Primary+Secondary"]],
                "verdict": "V12 wins smoothness.",
            },
            {
                "type": "chart",
                "kind": "bar",
                "title": "Oceans",
                "labels": ["Pacific", "Atlantic", "Indian"],
                "series": [{"name": "Area", "values": [165.2, 106.5, 70.6]}],
                "unit": "M km2",
            },
        ],
    }
    res = validate_cloud_payload(valid)
    assert len(res["blocks"]) == 3

    # Hostile HTML/script gets stripped cleanly in text & spoken; no script survives
    hostile = {
        "spoken": "Hello <script>alert(1)</script>boss.",
        "blocks": [
            {
                "type": "text",
                "markdown_lite": "# Heading\n[click](javascript:alert(1))\n<script>evil()</script>\n- **Safe** bullet",
            }
        ],
    }
    sanitized = validate_cloud_payload(hostile)
    assert "<script" not in sanitized["spoken"].lower()
    assert "<script" not in sanitized["blocks"][0]["markdown_lite"].lower()
    assert "javascript:" not in sanitized["blocks"][0]["markdown_lite"].lower()
    assert "**Heading**" in sanitized["blocks"][0]["markdown_lite"]

    # Reject unknown root/block keys, unknown block types, booleans-as-numbers, NaN/Inf, oversized
    with pytest.raises(CloudSchemaError):
        validate_cloud_payload({"spoken": "hi", "blocks": [], "extra": 1})
    with pytest.raises(CloudSchemaError):
        validate_cloud_payload({"spoken": "hi", "blocks": [{"type": "eval", "code": "1+1"}]})
    with pytest.raises(CloudSchemaError):
        validate_cloud_payload({"spoken": "hi", "blocks": [{"type": "text", "markdown_lite": "ok", "evil": 1}]})
    with pytest.raises(CloudSchemaError):
        validate_cloud_payload({"spoken": "hi", "blocks": [{"type": "text", "markdown_lite": "x"}] * 5})
    with pytest.raises(CloudSchemaError):
        validate_cloud_payload(
            {"spoken": "hi", "blocks": [{"type": "table", "title": "t", "columns": [str(i) for i in range(9)], "rows": []}]}
        )
    with pytest.raises(CloudSchemaError):
        validate_cloud_payload(
            {
                "spoken": "hi",
                "blocks": [
                    {
                        "type": "chart",
                        "kind": "bar",
                        "title": "t",
                        "labels": ["a"],
                        "series": [{"name": "s", "values": [math.nan]}],
                    }
                ],
            }
        )
    with pytest.raises(CloudSchemaError):
        validate_cloud_payload(
            {
                "spoken": "hi",
                "blocks": [
                    {
                        "type": "chart",
                        "kind": "pie",
                        "title": "t",
                        "labels": ["a"],
                        "series": [{"name": "s", "values": [True]}],
                    }
                ],
            }
        )

    # Single-retry repair succeeds on second attempt
    class FlakyProvider(CloudProvider):
        name = "fake"
        host = "example.invalid"

        def __init__(self, responses):
            self._responses = list(responses)
            self.calls = 0
            self.last_io_bytes = (42, 64)

        def generate(self, system, messages, schema=None):
            item = self._responses[self.calls]
            self.calls += 1
            if isinstance(item, Exception):
                raise item
            return item

    repair_ok = FlakyProvider(
        [
            CloudInvalidJsonError("bad json", raw_text="oops", request_bytes=10, response_bytes=12),
            {"spoken": "Fixed on retry, boss.", "blocks": []},
        ]
    )
    out_ok, req_b, resp_b, fallback_used = generate_validated_cloud_response(
        repair_ok, "sys", [{"role": "user", "text": "test"}]
    )
    assert repair_ok.calls == 2
    assert out_ok == {"spoken": "Fixed on retry, boss.", "blocks": []}
    assert req_b > 0 and resp_b > 0 and fallback_used is False

    # Still invalid after 1 repair -> falls back to spoken text only (no blocks, never >2 calls)
    always_bad = FlakyProvider(
        [
            CloudInvalidJsonError("bad1", raw_text="First sentence only. Second sentence.", request_bytes=10, response_bytes=20),
            {"spoken": "Recovered spoken line.", "blocks": [{"type": "unknown"}]},
        ]
    )
    out_fb, _, _, fb_flag = generate_validated_cloud_response(
        always_bad, "sys", [{"role": "user", "text": "test"}]
    )
    assert always_bad.calls == 2
    assert out_fb == {"spoken": "Recovered spoken line.", "blocks": []}
    assert fb_flag is True


def test_async_cloud_brain_quota_cancel_timeout_and_privacy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import sqlite3
    import time
    import keyring as kr
    from aide.app import AideBridge
    from aide.services.cloud_llm import CloudProvider

    kr_store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): "test-private-key-123"}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    import pathlib
    import shutil

    docs_dir = pathlib.Path.home() / f"aide_cloud_docs_{tmp_path.name}"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "secret.txt").write_text("TOP_SECRET_LOCAL_FILE_CONTENT", encoding="utf-8")

    class RecordingFakeProvider(CloudProvider):
        name = "gemini"
        host = "generativelanguage.googleapis.com"

        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []
            self.delay = 0.05
            self.last_io_bytes = (120, 240)
            self.reply: dict[str, Any] = {
                "spoken": "A V12 runs smoother than a V10, boss.",
                "blocks": [
                    {
                        "type": "table",
                        "title": "V12 vs V10",
                        "columns": ["Trait", "V10", "V12"],
                        "rows": [["Balance", "Good", "Primary+Secondary"]],
                    }
                ],
            }

        def generate(self, system, messages, schema=None):
            self.calls.append(list(messages))
            if self.delay > 0:
                time.sleep(self.delay)
            return self.reply

    fake = RecordingFakeProvider()
    bridge = AideBridge()
    try:
        bridge.cloud_brain._provider_factory = lambda _cfg, _k: fake
        said: list[str] = []
        monkeypatch.setattr(bridge.voice, "say", lambda text, **_kw: said.append(text))

        # 1. Offline kill-switch or cloud disabled -> Tier 0 misses without calling cloud
        assert bridge.brain.handle("who invented calculus") == "Didn't catch that."
        assert len(fake.calls) == 0

        # Read a private local file first in offline mode; subsequent cloud call MUST NOT leak file contents!
        bridge.cfg["files"]["allowed_roots"] = [str(docs_dir)]
        bridge.path_guard.set_allowed_roots([docs_dir])
        file_reply = bridge.brain.handle("read file secret.txt")
        assert "TOP_SECRET_LOCAL_FILE_CONTENT" in file_reply

        # Enable cloud & turn off offline mode & set model & cap=2
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)
        bridge.set_setting("cloud_model", "gemini-2.5-flash")
        bridge.cfg["cloud"]["daily_request_cap"] = 2

        # 2. Voice-originated async dispatch returns immediately (<250ms) WITHOUT speaking noisy filler
        said_before = len(said)
        t0 = time.perf_counter()
        bridge._on_voice_transcript("compare a V12 and a V10 engine")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 250
        assert len(said) == said_before
        assert bridge.brain.last_route == "cloud_pending"

        deadline = time.time() + 3.0
        seen_nav = None
        polled = bridge.poll_live_state()
        while time.time() < deadline:
            polled = bridge.poll_live_state()
            if polled.get("navigate_to"):
                seen_nav = polled["navigate_to"]
            if not polled["cloud_pending"]:
                break
            time.sleep(0.02)

        assert polled["cloud_pending"] is False
        assert polled["cloud_result"]["spoken"] == "A V12 runs smoother than a V10, boss."
        assert polled["settings"]["cloud_daily_used"] == 1
        assert seen_nav is None
        assert said[-1] == "A V12 runs smoother than a V10, boss."
        assert all("TOP_SECRET_LOCAL_FILE_CONTENT" not in json.dumps(c) for c in fake.calls)

        # 3. Cancellation on new input discards slow response cleanly
        fake.delay = 0.5
        fake.reply = {"spoken": "STALE_CANCELLED_REPLY", "blocks": []}
        bridge.send_command("explain quantum foam")
        time.sleep(0.05)
        bridge.send_command("what time is it")
        time.sleep(0.6)
        turns_text = json.dumps(bridge.poll_live_state()["transcript"])
        assert "STALE_CANCELLED_REPLY" not in turns_text
        assert "STALE_CANCELLED_REPLY" not in " ".join(said)

        # 4. Daily cap enforcement (used is now 2 == cap 2 -> 3rd call blocked without invoking fake)
        calls_before = len(fake.calls)
        cap_reply = bridge.brain.handle("explain dark matter")
        assert "limit" in cap_reply.lower()
        assert len(fake.calls) == calls_before

        # 5. Hard timeout yields in-character timeout reply and logs fail with zero content
        bridge.cfg["cloud"]["daily_request_cap"] = 10
        bridge.cfg["cloud"]["timeout_sec"] = 1.0
        fake.delay = 2.0
        bridge._on_voice_transcript("slow question")
        deadline2 = time.time() + 3.0
        while time.time() < deadline2 and bridge.poll_live_state()["cloud_pending"]:
            time.sleep(0.05)
        assert "timed out" in said[-1].lower()

        # Verify SQLite cloud_usage_daily and audit_events contain zero message text or API key
        with sqlite3.connect(tmp_path / "aide.db") as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(cloud_usage_daily)").fetchall()]
            assert cols == ["day", "count"]
            aud_rows = conn.execute("SELECT action, status, details FROM audit_events WHERE action LIKE 'cloud%'").fetchall()
            aud_dump = json.dumps(aud_rows)
            assert "test-private-key-123" not in aud_dump
            assert "explain quantum foam" not in aud_dump
            assert "slow question" not in aud_dump
            assert any(r[0] == "cloud_generate" and r[1] == "ok" and "req_bytes=" in r[2] for r in aud_rows)
            assert any(r[0] == "cloud_generate" and r[1] == "fail" and "HardTimeout" in r[2] for r in aud_rows)
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()
        shutil.rmtree(docs_dir, ignore_errors=True)


def test_results_ui_renderer_registry_svg_and_strict_csp() -> None:
    import pathlib
    from aide.app import CSP_HEADER

    ui_dir = config.ROOT / "aide" / "ui"
    results_js = (ui_dir / "results.js").read_text(encoding="utf-8")
    index_html = (ui_dir / "index.html").read_text(encoding="utf-8")
    styles_css = (ui_dir / "styles.css").read_text(encoding="utf-8")

    # Zero innerHTML or eval in results renderer; DOM built safely with createElement/textContent/SVG NS
    assert "innerHTML" not in results_js
    assert "outerHTML" not in results_js
    assert "insertAdjacentHTML" not in results_js
    assert "eval(" not in results_js
    assert "createElementNS" in results_js
    assert "registerBlockRenderer" in results_js
    assert "renderBlock" in results_js
    assert "renderPieSvg" in results_js and "renderBarOrLineSvg" in results_js
    assert "Copy as text" in results_js
    assert "Verify AI-generated data." in results_js
    assert "textContent" in results_js

    assert 'id="home-results-card"' in index_html
    assert 'id="home-results-host"' in index_html
    assert 'id="view-results"' not in index_html
    assert 'data-view="results"' not in index_html
    assert 'src="/results.js"' in index_html
    assert "http://" not in index_html and "https://" not in index_html
    assert "nth-child(even)" in styles_css and ".result-verdict" in styles_css

    assert "script-src 'self'" in CSP_HEADER
    assert "style-src 'self'" in CSP_HEADER
    assert "connect-src 'self'" in CSP_HEADER
    app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
    assert "cloud-ready-status" in index_html and "cloud-ready-status" in app_js
    assert "home-cloud-chip" in index_html and "home-cloud-chip" in app_js
    assert "chip-ok" in styles_css and "chip-ok" in app_js
    assert "Key saved in Windows Credential Manager" in app_js


def test_validator_exhaustive_bounds_and_malformed_inputs() -> None:
    import math
    from aide.services.cloud_schema import (
        MAX_CELL_CHARS,
        MAX_MARKDOWN_CHARS,
        MAX_SPOKEN_CHARS,
        CloudSchemaError,
        validate_cloud_payload,
    )

    for bad_root in ([], "hello", 123, None, {"spoken": "only spoken"}, {"blocks": []}):
        with pytest.raises(CloudSchemaError):
            validate_cloud_payload(bad_root)

    # Oversized strings & bounds: 21 table rows, 13 chart labels, 5 series, Inf, mismatched widths
    oversized_cases = [
        {"spoken": "x" * (MAX_SPOKEN_CHARS + 1), "blocks": []},
        {"spoken": "ok", "blocks": [{"type": "text", "markdown_lite": "a" * (MAX_MARKDOWN_CHARS + 1)}]},
        {"spoken": "ok", "blocks": [{"type": "text", "title": "t" * 121, "markdown_lite": "hi"}]},
        {
            "spoken": "ok",
            "blocks": [{"type": "table", "title": "t", "columns": ["a"], "rows": [["r"]] * 21}],
        },
        {
            "spoken": "ok",
            "blocks": [{"type": "table", "title": "t", "columns": ["a", "b"], "rows": [["only_one"]]}],
        },
        {
            "spoken": "ok",
            "blocks": [{"type": "table", "title": "t", "columns": ["c" * (MAX_CELL_CHARS + 1)], "rows": []}],
        },
        {
            "spoken": "ok",
            "blocks": [
                {
                    "type": "chart",
                    "kind": "line",
                    "title": "t",
                    "labels": [f"L{i}" for i in range(13)],
                    "series": [{"name": "s", "values": [1] * 13}],
                }
            ],
        },
        {
            "spoken": "ok",
            "blocks": [
                {
                    "type": "chart",
                    "kind": "bar",
                    "title": "t",
                    "labels": ["a", "b"],
                    "series": [{"name": f"s{i}", "values": [1, 2]} for i in range(5)],
                }
            ],
        },
        {
            "spoken": "ok",
            "blocks": [
                {
                    "type": "chart",
                    "kind": "bar",
                    "title": "t",
                    "labels": ["a", "b"],
                    "series": [{"name": "s", "values": [1]}],
                }
            ],
        },
        {
            "spoken": "ok",
            "blocks": [
                {
                    "type": "chart",
                    "kind": "line",
                    "title": "t",
                    "labels": ["a"],
                    "series": [{"name": "s", "values": [math.inf]}],
                }
            ],
        },
    ]
    for case in oversized_cases:
        with pytest.raises(CloudSchemaError):
            validate_cloud_payload(case)


def test_cloud_no_key_history_cap_and_auth_error_zero_leak(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import time
    import urllib.error
    import keyring as kr
    from aide.app import AideBridge
    from aide.services.cloud_llm import CloudAuthError, CloudProvider, GeminiProvider

    kr_store: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")

    class HistoryFakeProvider(CloudProvider):
        name = "gemini"
        host = "generativelanguage.googleapis.com"

        def __init__(self) -> None:
            self.seen_messages: list[list[dict[str, str]]] = []
            self.fail_auth = False
            self.last_io_bytes = (60, 120)

        def generate(self, system, messages, schema=None):
            self.seen_messages.append(list(messages))
            if self.fail_auth:
                raise CloudAuthError("HTTP 401 rejected")
            return {"spoken": f"Reply #{len(self.seen_messages)}, boss.", "blocks": []}

    fake = HistoryFakeProvider()
    bridge = AideBridge()
    try:
        bridge.cloud_brain._provider_factory = lambda _cfg, _k: fake
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)
        bridge.set_setting("cloud_model", "gemini-2.5-flash")

        # 1. No key saved -> misses locally without invoking cloud provider
        assert bridge.brain.handle("who discovered penicillin") == "Didn't catch that."
        assert len(fake.seen_messages) == 0

        # 2. Save key and run 7 sequential turns -> provider history stays capped at MAX_HISTORY_TURNS + current utterance
        from aide.services.cloud_brain import MAX_HISTORY_TURNS

        secret = "test-ultra-secret-never-leak-42"
        bridge.set_cloud_key(secret)
        for q in ("q1", "q2", "q3", "q4", "q5", "q6", "q7"):
            bridge.send_command(q)
            deadline = time.time() + 2.0
            while time.time() < deadline and bridge.poll_live_state()["cloud_pending"]:
                time.sleep(0.02)

        assert len(fake.seen_messages) == 7
        assert len(fake.seen_messages[-1]) <= MAX_HISTORY_TURNS + 1

        # 3. Auth failure delivers in-character error and NEVER leaks key in poll_live_state/audit/voice diag
        fake.fail_auth = True
        bridge.send_command("question five")
        deadline2 = time.time() + 2.0
        while time.time() < deadline2 and bridge.poll_live_state()["cloud_pending"]:
            time.sleep(0.02)

        all_outputs = json.dumps(
            {
                "live": bridge.poll_live_state(),
                "snap": bridge.get_snapshot(),
                "audit": bridge.get_audit(),
                "voice": bridge.get_voice_diagnostics(),
            }
        )
        assert "rejected" in all_outputs.lower()
        assert secret not in all_outputs

        # 4. Also verify GeminiProvider scrubs key from URLError reasons
        def fail_urlopen(_req, timeout=12):
            raise urllib.error.URLError(f"boom while using {secret}")

        real_prov = GeminiProvider(model="gemini-2.5-flash", api_key=secret, urlopen_fn=fail_urlopen)
        with pytest.raises(Exception) as exc_info:
            real_prov.generate("sys", [{"role": "user", "text": "hi"}], None)
        assert secret not in str(exc_info.value)
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_cloud_connection_voice_command_and_default_model_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import keyring as kr
    from aide.app import AideBridge

    kr_store: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")

    bridge = AideBridge()
    try:
        # 1. Default model in settings payload defaults cleanly without typing model name
        s0 = bridge.poll_live_state()["settings"]
        assert s0["cloud_model"] == config.DEFAULT_GEMINI_MODEL
        assert s0["cloud_connected"] is False

        # 2. Disabled / Offline / No-key honest replies via assistant command
        r_off = bridge.brain.handle("are you connected to cloud")
        assert r_off.lower().startswith("no, sir.")
        assert bridge.brain.last_route == "cloud_status"

        bridge.set_setting("cloud_enabled", True)
        assert "offline mode" in bridge.brain.handle("is gemini connected").lower()

        bridge.set_setting("offline_mode", False)
        assert "no gemini api key" in bridge.brain.handle("are you connected to the cloud?").lower()

        # 3. With key saved + cloud enabled + offline false (even with blank config.model), connected!
        bridge.set_cloud_key("test-connected-key-123")
        assert bridge.cloud_brain.is_eligible(bridge.cfg) is True
        assert bridge.poll_live_state()["settings"]["cloud_connected"] is True
        r_yes = bridge.brain.handle("are you connected to cloud")
        assert r_yes.lower().startswith("yes, sir.")
        assert "gemini" in r_yes.lower()

        # Whisper mishear "RU Connected To Claude." still matches local cloud_status
        r_whisper = bridge.brain.handle("RU Connected To Claude.")
        assert r_whisper.lower().startswith("yes, sir.")
        assert bridge.brain.last_route == "cloud_status"
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_voice_engine_suppresses_tts_speaker_echo(tmp_path: Any) -> None:
    from aide.services.voice_engine import VoiceEngine

    cfg = config.load()
    received: list[str] = []
    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log", on_transcript=received.append)

    ve._record_tts_spoken("On it, boss.", playing=True)
    ve._record_tts_spoken("On it, boss.", playing=False)
    ve._record_tts_spoken("Right on schedule, boss. Shall we crack on with something productive?", playing=True)
    ve._record_tts_spoken("Right on schedule, boss. Shall we crack on with something productive?", playing=False)
    ve._record_tts_spoken("Your local calendar has no upcoming events.", playing=True)
    ve._record_tts_spoken("Your local calendar has no upcoming events.", playing=False)

    # Exact & combined speaker echoes must be suppressed
    ve._dispatch_transcript("On it, boss.")
    ve._dispatch_transcript("Hi Jarvis. On it, boss. Right on schedule, boss. Shall we crack on with something productive?")
    ve._dispatch_transcript("Your local calendar has no upcoming events.")
    assert received == []

    # Legitimate user commands remain untouched
    ve._dispatch_transcript("What time is it?")
    ve._dispatch_transcript("Show my calendar")
    ve._dispatch_transcript("Compare a V10 and a V12 engine")
    assert received == ["What time is it?", "Show my calendar", "Compare a V10 and a V12 engine"]


def test_tier0_avoids_time_travel_go_ahead_and_song_question_hijacks(tmp_path: Any) -> None:
    from aide.brain import Brain
    from aide.security.audit import AuditLogger
    from aide.security.path_safety import PathGuard
    from aide.services.app_index import AppIndex
    from aide.services.music_library import MusicLibrary
    from aide.services.system_actions import SystemActions

    cfg = config.load()
    audit = AuditLogger(tmp_path / "audit.db")
    guard = PathGuard([tmp_path], audit=audit)
    music = MusicLibrary(cfg, audit)
    brain = Brain(cfg, SystemActions(AppIndex(cfg, audit), guard, audit), audit, music=music)
    try:
        # 1. Real clock queries still work
        assert "it's " in brain.handle("what's your time now?").lower()
        assert brain.last_route == "get_datetime"

        # 2. Conceptual / conversational questions must NOT be hijacked by clock or music
        r_tt = brain.handle("What do you think is time travel possible?")
        assert brain.last_route != "get_datetime"
        assert r_tt == "Didn't catch that."

        r_go = brain.handle("Go ahead.")
        assert brain.last_route != "music_control"
        assert r_go == "Didn't catch that."

        r_song = brain.handle("If you had to suggest me a song, what would it be right now?")
        assert brain.last_route != "play_music"
        assert r_song == "Didn't catch that."

        # 3. Greeting after a tool call does NOT inherit stale last_executed_tool
        brain.handle("skip forward")
        assert brain.last_route == "music_control"
        brain.handle("Jarvis.")
        assert brain.last_route != "music_control"

        # 4. "Check the net and tell me who is the trending song right now." must NOT hijack into open_app
        r_trend = brain.handle("Check the net and tell me who is the trending song right now.")
        assert brain.last_route != "open_app"
        assert "which app" not in r_trend.lower()

        r_sky = brain.handle("Show me why the sky is blue.")
        assert brain.last_route != "open_app"
        assert r_sky == "Didn't catch that."
    finally:
        audit.close()


def test_live_data_fetchers_and_network_guard_scoping(tmp_path: Any) -> None:
    import io
    from aide.security.audit import AuditLogger
    from aide.security.network_guard import NetworkGuard
    from aide.services.live_data import fetch_live_context

    # 1. NetworkGuard live_data_scope enforces online + cloud_enabled + live_web_enabled + 443 + exact host
    audit = AuditLogger(tmp_path / "audit.db")
    guard = NetworkGuard(
        audit=audit,
        offline_mode=False,
        cloud_enabled=True,
        cloud_host=GEMINI_HOST,
        live_web_enabled=True,
    )
    try:
        assert guard.check_target("api.open-meteo.com", 443)[0] is False
        with guard.live_data_scope("api.open-meteo.com"):
            assert guard.check_target("api.open-meteo.com", 443) == (True, "live_web_https")
            assert guard.check_target("api.open-meteo.com", 80)[0] is False
            assert guard.check_target("example.com", 443)[0] is False
            guard.set_live_web_enabled(False)
            assert guard.check_target("api.open-meteo.com", 443)[0] is False
            guard.set_live_web_enabled(True)
            guard.set_offline_mode(True)
            assert guard.check_target("api.open-meteo.com", 443)[0] is False
        guard.set_offline_mode(False)
        assert guard.check_target("api.open-meteo.com", 443)[0] is False
    finally:
        audit.close()

    # 2. Mocked live_data fetchers parse weather, trending music, and web snippets with zero real HTTP
    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.close()

    def fake_urlopen(req, timeout=4.0):
        u = req.full_url
        if "geocoding-api.open-meteo.com" in u:
            return FakeResp(json.dumps({"results": [{"name": "Surat", "admin1": "Gujarat", "country_code": "IN", "latitude": 21.19, "longitude": 72.83}]}).encode())
        if "api.open-meteo.com" in u:
            return FakeResp(json.dumps({"current": {"temperature_2m": 28.5, "apparent_temperature": 29.0, "relative_humidity_2m": 52, "wind_speed_10m": 10.2, "weather_code": 0}, "daily": {"temperature_2m_max": [32.0], "temperature_2m_min": [20.5]}}).encode())
        if "rss.marketingtools.apple.com" in u:
            return FakeResp(json.dumps({"feed": {"results": [{"name": "Test Hit", "artistName": "Test Artist"}]}}).encode())
        if "api.duckduckgo.com" in u:
            return FakeResp(json.dumps({"AbstractText": "Public encyclopedia summary."}).encode())
        return FakeResp(b"{}")

    wx_ctx, wx_kind = fetch_live_context("What is the weather at Surat right now?", urlopen_fn=fake_urlopen)
    assert wx_kind == "weather"
    assert "Surat" in wx_ctx and "28.5" in wx_ctx and "Clear sky" in wx_ctx

    tr_ctx, tr_kind = fetch_live_context("Check the net and tell me the trending song right now.", urlopen_fn=fake_urlopen)
    assert tr_kind == "music_charts"
    assert "Test Hit" in tr_ctx and "Test Artist" in tr_ctx

    wb_ctx, wb_kind = fetch_live_context("Check the net for Python releases", urlopen_fn=fake_urlopen)
    assert wb_kind == "web_ref"
    assert "Public encyclopedia summary." in wb_ctx

    # Mood / everyday advice containing "right now" must NOT trigger spurious web searches
    mood_ctx, mood_kind = fetch_live_context("If my mood is bad, what should I do right now?", urlopen_fn=fake_urlopen)
    assert mood_ctx == "" and mood_kind == ""

    # Whisper mishear "current pending song" still fetches trending charts
    pend_ctx, pend_kind = fetch_live_context("What is the current pending song worldwide?", urlopen_fn=fake_urlopen)
    assert pend_kind == "music_charts"
    assert "Test Hit" in pend_ctx


def test_vacation_planning_save_to_desktop_shutup_and_transient_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import pathlib
    import tempfile
    import time as _time
    import keyring as kr
    from aide.app import AideBridge
    from aide.security.path_safety import PathAccessError
    from aide.services.cloud_llm import CloudTransientError

    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_plan_test_") as td:
        safe_dir = pathlib.Path(td)
        desktop = safe_dir / "Desktop"
        docs = safe_dir / "Documents"
        desktop.mkdir()
        docs.mkdir()

        store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): "test-plan-dummy-key"}
        monkeypatch.setattr(kr, "set_password", lambda s, n, v: store.__setitem__((s, n), v))
        monkeypatch.setattr(kr, "get_password", lambda s, n: store.get((s, n)))
        monkeypatch.setattr(kr, "delete_password", lambda s, n: store.pop((s, n), None))
        monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
        monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")

        base_cfg = config.load()
        base_cfg["files"]["allowed_roots"] = [str(docs), str(desktop)]
        base_cfg["security"]["offline_mode"] = False
        base_cfg["cloud"]["enabled"] = True
        base_cfg["cloud"]["model"] = "gemini-3.5-flash-lite"
        base_cfg["cloud"]["live_web_enabled"] = False
        monkeypatch.setattr(config, "load", lambda: base_cfg)

        bridge = AideBridge()
        try:
            # 1. "Shut up." must NOT trigger close_app picker
            r_quiet = bridge.brain.handle("Shut up.")
            assert bridge.brain.last_route == "voice_quiet"
            assert "which app" not in r_quiet.lower()

            # 2. Fake Cloud provider simulating transient error -> auto retry -> rich travel plan
            calls: list[list[dict[str, str]]] = []
            attempts = {"n": 0}

            class PlanFakeProvider:
                name = "gemini"
                host = GEMINI_HOST
                last_io_bytes = (600, 1400)

                def generate(self, system: str, messages: list[dict[str, str]], schema: Any) -> dict[str, Any]:
                    attempts["n"] += 1
                    calls.append(list(messages))
                    if attempts["n"] == 1:
                        raise CloudTransientError("Gemini temporary error (HTTP 503)")
                    return {
                        "spoken": "Here is a 5-day Zurich family itinerary, sir. Tell me if you want changes or to save it.",
                        "blocks": [
                            {
                                "type": "text",
                                "title": "5-Day Zurich Family Itinerary",
                                "markdown_lite": "**Day 1: Old Town & Lake Zurich**\n- Gentle riverside walk\n- Lake Zurich ferry cruise",
                            },
                            {
                                "type": "table",
                                "title": "Estimated Family Budget",
                                "columns": ["Category", "Estimate"],
                                "rows": [["Stay (4 nights)", "CHF 1,100"], ["Swiss Pass", "CHF 480"]],
                                "verdict": "Relaxed pace ideal for parents.",
                            },
                        ],
                    }

            bridge.cloud_brain._provider_factory = lambda _c, _k: PlanFakeProvider()  # noqa: SLF001
            bridge.send_command("5 days in May with my parents, scenic trains and easy pace")
            for _ in range(60):
                if not bridge.cloud_brain.is_pending():
                    break
                _time.sleep(0.05)

            assert attempts["n"] == 2  # Retried transient 503 cleanly once
            snap = bridge.poll_live_state()
            assert snap["cloud_result"] is not None
            assert len(snap["cloud_result"]["blocks"]) == 2

            # 3. Offline fallback: "save all that in a document..." & rename run locally when cloud is offline
            bridge.cfg["security"]["offline_mode"] = True
            save_msg = bridge.brain.handle("save all that in a document and store it on desktop")
            assert save_msg.lower().startswith("saved ")
            assert "desktop" in save_msg.lower()
            assert (desktop / "5-Day_Zurich_Family_Itinerary.txt").exists()
            saved_text = (desktop / "5-Day_Zurich_Family_Itinerary.txt").read_text(encoding="utf-8")
            assert "5-Day Zurich Family Itinerary" in saved_text
            assert "Lake Zurich ferry cruise" in saved_text
            assert "Estimated Family Budget" in saved_text

            # 3b. Natural rename on most recently created file works & prompts when name omitted
            ask_ren = bridge.brain.handle("The files rename it.")
            assert "rename that file to" in ask_ren.lower()
            ren_msg = bridge.brain.handle(
                "Rename the file you just created on my desktop folder to just Switzerland Plan"
            )
            assert "switzerland_plan.txt" in ren_msg.lower()
            assert (desktop / "Switzerland_Plan.txt").exists()
            assert not (desktop / "5-Day_Zurich_Family_Itinerary.txt").exists()
            bridge.cfg["security"]["offline_mode"] = False

            # 4. UI "Save to Desktop" bridge button creates a second non-colliding file cleanly
            ui_res = bridge.save_cloud_result("Desktop", "Zurich Family Trip", ".txt")
            assert ui_res["ok"] is True
            assert (desktop / "Zurich_Family_Trip.txt").exists()

            # 5. One-shot "plan ... and save it on desktop" auto-saves once Gemini finishes
            bridge.send_command("plan a 3-day Zurich family trip and save it on desktop")
            for _ in range(60):
                if not bridge.cloud_brain.is_pending():
                    break
                _time.sleep(0.05)
            assert len(list(desktop.glob("*.txt"))) == 3

            # 6. Jarvis Live Mode toggle + voice commands + calm pause settings
            assert bridge.voice.live_mode is False
            assert bridge.voice._live_silence_sec >= 2.0  # noqa: SLF001
            assert bridge.voice._live_max_sec >= 40.0  # noqa: SLF001
            assert bridge.voice._live_wait_sec >= 20.0  # noqa: SLF001

            r_live_on = bridge.brain.handle("start live mode")
            assert "live conversation mode is active" in r_live_on.lower()
            assert bridge.voice.live_mode is True
            assert bridge.poll_live_state()["settings"]["live_mode_enabled"] is True

            r_live_off = bridge.brain.handle("stop live mode")
            assert "ended live conversation mode" in r_live_off.lower()
            assert bridge.voice.live_mode is False

            t_ui = bridge.toggle_live_mode(True)
            assert t_ui["live_mode_enabled"] is True
            assert bridge.toggle_live_mode(False)["live_mode_enabled"] is False

            # 7. PathGuard refuses unsafe extension, overwrite rename, or path outside allowed_roots
            with pytest.raises(PathAccessError):
                bridge.path_guard.write_document_safe(desktop / "bad.exe", "nope")
            with pytest.raises(PathAccessError):
                bridge.path_guard.write_document_safe(safe_dir / "escape.txt", "nope")
            with pytest.raises(PathAccessError):
                bridge.path_guard.rename_document_safe(
                    desktop / "Switzerland_Plan.txt",
                    desktop / "Zurich_Family_Trip.txt",
                )
        finally:
            bridge.shutdown()
            bridge.network_guard.uninstall()


def test_stage_a_error_categories_runtime_audit_and_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import io
    import json
    import time
    import urllib.error
    import keyring as kr
    from aide.app import AideBridge
    from aide.security.network_guard import NetworkBlockedError
    from aide.services.cloud_brain import CloudBrainCoordinator, classify_cloud_error
    from aide.services.cloud_llm import (
        CloudAuthError,
        CloudConfigError,
        CloudInvalidJsonError,
        CloudModelError,
        CloudProvider,
        CloudRateLimitError,
        CloudTimeoutError,
        GeminiProvider,
    )

    secret = "test-stage-a-secret-key-999"
    kr_store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): secret}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    runtime_log = tmp_path / "runtime.log"
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", runtime_log)

    # 1. Direct classify_cloud_error coverage across all categories
    assert classify_cloud_error(CloudTimeoutError("t"))[0] == "timeout"
    assert classify_cloud_error(CloudRateLimitError("r"))[0] == "quota_cap"
    assert classify_cloud_error(CloudAuthError("a"))[0] == "auth"
    assert classify_cloud_error(CloudConfigError("Missing cloud API key."))[0] == "auth"
    assert classify_cloud_error(NetworkBlockedError("blocked"))[0] == "network_blocked"
    assert classify_cloud_error(CloudModelError("bad model"), model_name="bad-m")[0] == "bad_model"
    assert classify_cloud_error(CloudInvalidJsonError("bad json"))[0] == "invalid_response"

    # 2. GeminiProvider raises CloudModelError on HTTP 404 or bad model syntax
    def fake_404(_req, timeout=12):
        raise urllib.error.HTTPError(
            "https://generativelanguage.googleapis.com/v1beta/models/bogus:generateContent",
            404,
            "Not Found",
            {},
            io.BytesIO(b'{"error": {"message": "models/bogus is not found"}}'),
        )

    with pytest.raises(CloudModelError):
        GeminiProvider(model="bogus-model", api_key=secret, urlopen_fn=fake_404).generate(
            "sys", [{"role": "user", "text": "hi"}]
        )
    with pytest.raises(CloudModelError):
        GeminiProvider(model="bad model with spaces", api_key=secret).generate(
            "sys", [{"role": "user", "text": "hi"}]
        )

    # 3. End-to-end CloudBrainCoordinator errors log category to audit + runtime.log with zero secret leakage
    class ScriptedProvider(CloudProvider):
        name = "gemini"
        host = GEMINI_HOST

        def __init__(self, outcome: Any) -> None:
            self._outcome = outcome
            self.last_io_bytes = (32, 16)

        def generate(self, system: str, messages: list[dict[str, str]], schema: dict[str, Any] | None = None):
            if isinstance(self._outcome, BaseException):
                raise self._outcome
            return self._outcome

    bridge = AideBridge()
    try:
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)

        scenarios: list[tuple[str, BaseException, str]] = [
            ("timeout", CloudTimeoutError(f"timed out with {secret}"), "timed out"),
            ("quota_cap", CloudRateLimitError("HTTP 429"), "rate limit"),
            ("auth", CloudAuthError(f"HTTP 403 {secret}"), "rejected"),
            ("network_blocked", NetworkBlockedError("Offline Mode blocked"), "networkguard"),
            ("bad_model", CloudModelError("HTTP 404 model not found"), "model"),
            ("invalid_response", CloudInvalidJsonError("HTTP body not JSON", raw_text="", request_bytes=12, response_bytes=8), "invalid response"),
        ]
        for expected_cat, exc, expected_phrase in scenarios:
            bridge.cloud_brain._provider_factory = lambda _c, _k, e=exc: ScriptedProvider(e)  # noqa: SLF001
            bridge.send_command(f"explain topic {expected_cat} in detail")
            assert bridge.brain.last_route == "cloud_pending"
            deadline = time.time() + 2.0
            while time.time() < deadline and bridge.cloud_brain.is_pending():
                time.sleep(0.02)
            st = bridge.poll_live_state()["settings"]
            assert st["cloud_status_state"] == "error"
            assert st["cloud_last_error"]["category"] == expected_cat
            assert expected_phrase in st["cloud_last_error"]["message"].lower()

        # Verify daily quota cap sets quota_cap error state and short honest reply
        bridge.cfg["cloud"]["daily_request_cap"] = 1
        bridge.set_setting("cloud_humor", "dry")
        # Force daily_request_cap via config dict directly since used >= 1
        bridge.cfg["cloud"]["daily_request_cap"] = 0
        cap_reply = bridge.brain.handle("explain relativity")
        assert "daily request limit reached" in cap_reply.lower()
        assert bridge.poll_live_state()["settings"]["cloud_status_state"] == "quota_reached"

        # Verify runtime.log and audit_events recorded every category and zero secrets
        rt_txt = runtime_log.read_text(encoding="utf-8")
        assert secret not in rt_txt
        for cat in ("timeout", "quota_cap", "auth", "network_blocked", "bad_model", "invalid_response"):
            assert f"category={cat}" in rt_txt
        aud_dump = json.dumps(bridge.audit.recent(50))
        assert secret not in aud_dump
        for cat in ("timeout", "quota_cap", "auth", "network_blocked", "bad_model", "invalid_response"):
            assert f"category={cat}" in aud_dump

        # Verify subsequent success clears error state
        bridge.cfg["cloud"]["daily_request_cap"] = 200
        bridge.cloud_brain._provider_factory = lambda _c, _k: ScriptedProvider(  # noqa: SLF001
            {"spoken": "All clear, sir.", "blocks": []}
        )
        bridge.send_command("say hello")
        deadline2 = time.time() + 2.0
        while time.time() < deadline2 and bridge.cloud_brain.is_pending():
            time.sleep(0.02)
        st_ok = bridge.poll_live_state()["settings"]
        assert st_ok["cloud_last_error"] is None
        assert st_ok["cloud_status_state"] == "connected"
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_stage_a_config_precedence_effective_view_and_cloud_status_states(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import keyring as kr
    from aide.app import AideBridge

    kr_store: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_file)
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", tmp_path / "runtime.log")

    # 1. Explicit precedence: settings.json > config.toml > defaults
    cfg_base, src_base = config.load_with_sources()
    eff_model, model_src = config.resolve_cloud_model(cfg_base, src_base)
    assert eff_model == "gemini-3.8-flash"
    assert model_src == "config.toml"
    assert src_base["name"] == "config.toml"
    # Blank model falls back to DEFAULT_GEMINI_MODEL
    blank_cfg = {"cloud": {"provider": "gemini", "model": ""}}
    blank_model, blank_src = config.resolve_cloud_model(blank_cfg)
    assert blank_model == config.DEFAULT_GEMINI_MODEL == "gemini-3.8-flash"
    assert blank_src == "default"

    # Blank model="" in settings.json must not erase config.toml's model
    config.save_override("cloud", "model", "")
    cfg_blank_ovr, src_blank_ovr = config.load_with_sources()
    assert config.resolve_cloud_model(cfg_blank_ovr, src_blank_ovr) == ("gemini-3.8-flash", "config.toml")

    # Write override in settings.json -> wins over config.toml and default
    config.save_override("cloud", "model", "gemini-3.6-flash")
    config.save_override("cloud", "enabled", True)
    cfg_ovr, src_ovr = config.load_with_sources()
    eff_model_2, model_src_2 = config.resolve_cloud_model(cfg_ovr, src_ovr)
    assert eff_model_2 == "gemini-3.6-flash"
    assert model_src_2 == "settings.json"
    assert src_ovr["cloud.enabled"] == "settings.json"

    # Reset settings.json for clean Bridge state transitions
    settings_file.unlink()
    bridge = AideBridge()
    try:
        eff = bridge.get_effective_config()
        assert eff["precedence"] == "settings.json > config.toml > defaults"
        by_key = {row["key"]: row for row in eff["items"]}
        assert by_key["cloud.model"]["value"] == "gemini-3.8-flash"
        assert by_key["cloud.model"]["source"] == "config.toml"
        assert by_key["name"]["source"] == "config.toml"

        # Startup probe skipped cleanly when disabled
        p_skip = bridge.run_startup_cloud_probe(async_run=False)
        assert p_skip is not None
        assert p_skip["status"] == "skipped"
        assert p_skip["error_category"] == "disabled"
        assert p_skip["model"] == "gemini-3.8-flash"

        # Status indicator transitions: disabled -> offline_mode -> key_missing -> connected -> quota_low -> quota_reached
        assert bridge.poll_live_state()["settings"]["cloud_status_state"] == "disabled"

        bridge.set_setting("cloud_enabled", True)
        assert bridge.poll_live_state()["settings"]["cloud_status_state"] == "offline_mode"

        bridge.set_setting("offline_mode", False)
        assert bridge.poll_live_state()["settings"]["cloud_status_state"] == "key_missing"

        bridge.set_cloud_key("test-stage-a-key-123")
        st_conn = bridge.poll_live_state()["settings"]
        assert st_conn["cloud_status_state"] == "connected"
        assert st_conn["cloud_daily_used"] == 0
        assert st_conn["cloud_daily_cap"] == 200

        # Startup probe ok + error categories
        bridge.cloud_brain._provider_factory = lambda _c, _k: type(  # noqa: SLF001
            "ProbeOk", (), {"last_io_bytes": (16, 20), "generate": lambda self, s, m, sc=None: {"spoken": "OK", "blocks": []}}
        )()
        p_ok = bridge.run_startup_cloud_probe(async_run=False)
        assert p_ok is not None
        assert p_ok["status"] == "ok"
        assert p_ok["error_category"] is None
        assert p_ok["model"] == "gemini-3.8-flash"

        from aide.services.cloud_llm import CloudModelError
        bridge.cloud_brain._provider_factory = lambda _c, _k: type(  # noqa: SLF001
            "ProbeBad", (), {"last_io_bytes": (16, 0), "generate": lambda self, s, m, sc=None: (_ for _ in ()).throw(CloudModelError("bad"))}
        )()
        p_err = bridge.run_startup_cloud_probe(async_run=False)
        assert p_err is not None
        assert p_err["status"] == "error"
        assert p_err["error_category"] == "bad_model"
        bridge.cloud_brain.clear_last_error()

        # Override model via settings.json and verify effective view reflects source=settings.json
        bridge.set_setting("cloud_model", "gemini-3.6-flash")
        eff2 = bridge.get_effective_config()
        by_key2 = {row["key"]: row for row in eff2["items"]}
        assert by_key2["cloud.model"]["value"] == "gemini-3.6-flash"
        assert by_key2["cloud.model"]["source"] == "settings.json"

        # Quota low when remaining <= max(5, 10% of cap)
        bridge.cfg["cloud"]["daily_request_cap"] = 10
        for _ in range(6):
            bridge.audit.try_consume_cloud_quota(10)
        st_low = bridge.poll_live_state()["settings"]
        assert st_low["cloud_daily_used"] == 6
        assert st_low["cloud_status_state"] == "quota_low"

        # Quota reached when used == cap
        for _ in range(4):
            bridge.audit.try_consume_cloud_quota(10)
        st_full = bridge.poll_live_state()["settings"]
        assert st_full["cloud_daily_used"] == 10
        assert st_full["cloud_status_state"] == "quota_reached"
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_stage_b_tool_declarations_and_gemini_tool_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import json
    from aide.brain import Brain
    from aide.security.audit import AuditLogger
    from aide.security.network_guard import NetworkGuard
    from aide.security.path_safety import PathGuard
    from aide.services.app_index import AppIndex
    from aide.services.cloud_llm import GEMINI_HOST, GeminiProvider
    from aide.services.system_actions import SystemActions

    cfg = config.load()
    audit = AuditLogger(tmp_path / "audit.db")
    guard = PathGuard([tmp_path], audit=audit)
    net = NetworkGuard(audit=audit, offline_mode=False, cloud_enabled=True, cloud_host=GEMINI_HOST)
    net.install()
    brain = Brain(cfg, SystemActions(AppIndex(cfg, audit), guard, audit), audit)
    try:
        decls = brain.registry.to_gemini_declarations()
        decl_names = {d["name"] for d in decls}
        assert decl_names == set(brain.registry.list_names())
        assert "save_document" in decl_names
        assert "rename_file" in decl_names
        for d in decls:
            assert d["parameters"]["type"] == "object"
            assert isinstance(d["parameters"]["properties"], dict)

        # 1. Multi-step functionCall -> functionResponse -> final JSON via NetworkGuard
        seen_bodies: list[dict[str, Any]] = []
        step = {"i": 0}

        class FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> "FakeResp":
                return self

            def __exit__(self, *args: Any) -> None:
                pass

        def fake_urlopen(req: Any, timeout: float = 10.0) -> FakeResp:
            seen_bodies.append(json.loads(req.data.decode("utf-8")))
            idx = step["i"]
            step["i"] += 1
            if idx == 0:
                payload = {
                    "candidates": [
                        {"content": {"parts": [{"functionCall": {"name": "calculate", "args": {"expression": "15 * 4"}}}]}}
                    ]
                }
            elif idx == 1:
                payload = {
                    "candidates": [
                        {"content": {"parts": [{"functionCall": {"name": "get_datetime", "args": {}}}]}}
                    ]
                }
            else:
                payload = {
                    "candidates": [
                        {"content": {"parts": [{"text": json.dumps({"spoken": "15 times 4 is 60, sir.", "blocks": []})}]}}
                    ]
                }
            return FakeResp(json.dumps(payload).encode("utf-8"))

        prov = GeminiProvider(
            model="gemini-3.5-flash-lite",
            api_key="test-tool-key",
            request_scope=net.cloud_request_scope,
            urlopen_fn=fake_urlopen,
        )
        out = prov.generate_with_tools(
            "sys",
            [{"role": "user", "text": "what is 15 * 4 and what time is it?"}],
            tools=decls,
            tool_executor=lambda n, a: (
                lambda r: {"ok": r.ok, "output": r.output, "needs_confirm": r.needs_confirm}
            )(brain.registry.execute(n, a)),
            max_iterations=4,
        )
        assert len(seen_bodies) == 3
        assert seen_bodies[0]["tools"][0]["functionDeclarations"]
        assert seen_bodies[1]["contents"][-1]["parts"][0]["functionResponse"]["name"] == "calculate"
        assert "60" in seen_bodies[1]["contents"][-1]["parts"][0]["functionResponse"]["response"]["output"]
        assert "60" in out["spoken"]

        # 2. 4-iteration loop cap stops stubborn endless functionCall cleanly
        loop_count = {"n": 0}

        def endless_urlopen(req: Any, timeout: float = 10.0) -> FakeResp:
            loop_count["n"] += 1
            payload = {
                "candidates": [
                    {"content": {"parts": [{"functionCall": {"name": "get_datetime", "args": {}}}]}}
                ]
            }
            return FakeResp(json.dumps(payload).encode("utf-8"))

        prov2 = GeminiProvider(
            model="gemini-3.5-flash-lite",
            api_key="test-tool-key",
            request_scope=net.cloud_request_scope,
            urlopen_fn=endless_urlopen,
        )
        capped = prov2.generate_with_tools(
            "sys",
            [{"role": "user", "text": "loop"}],
            tools=decls,
            tool_executor=lambda n, a: {"ok": True, "output": "Today is Friday.", "needs_confirm": False},
            max_iterations=4,
        )
        assert loop_count["n"] == 4
        assert "Friday" in capped["spoken"]
    finally:
        net.uninstall()
        audit.close()


def test_stage_b_risky_tool_confirmation_and_guards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import pathlib
    import tempfile
    import time as _time
    import keyring as kr
    from aide.app import AideBridge

    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_stageb_confirm_") as td:
        safe_dir = pathlib.Path(td)
        desktop = safe_dir / "Desktop"
        desktop.mkdir()
        src_file = desktop / "Old_Notes.txt"
        src_file.write_text("Meeting summary", encoding="utf-8")

        kr_store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): "test-stage-b-key"}
        monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
        monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
        monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
        monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
        monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
        monkeypatch.setattr(config, "RUNTIME_LOG_PATH", tmp_path / "runtime.log")

        base_cfg = config.load()
        base_cfg["files"]["allowed_roots"] = [str(desktop)]
        base_cfg["files"]["default_save_folder"] = "Desktop"
        base_cfg["security"]["offline_mode"] = False
        base_cfg["cloud"]["enabled"] = True
        base_cfg["cloud"]["live_web_enabled"] = False
        monkeypatch.setattr(config, "load", lambda: base_cfg)

        class ToolFakeProvider:
            name = "gemini"
            host = "generativelanguage.googleapis.com"
            last_io_bytes = (80, 120)

            def __init__(self, tool_name: str, tool_args: dict[str, Any]) -> None:
                self._tname = tool_name
                self._targs = tool_args

            def generate(self, system: str, messages: list[dict[str, str]], schema: Any = None) -> dict[str, Any]:
                return {"spoken": "Unexpected fallback", "blocks": []}

            def generate_with_tools(self, system, messages, *, tools=None, tool_executor=None, schema=None, max_iterations=4):
                assert tool_executor is not None
                res = tool_executor(self._tname, self._targs)
                return {
                    "spoken": res["output"],
                    "blocks": [],
                }

        bridge = AideBridge()
        try:
            # 1. PathGuard blocks out-of-root read even when triggered via Cloud tool executor
            blocked = bridge._execute_cloud_tool("read_file", {"file_name": r"C:\Windows\System32\drivers\etc\hosts"})  # noqa: SLF001
            assert blocked["ok"] is False
            assert "blocked" in blocked["output"].lower() or "outside" in blocked["output"].lower()

            # 2. Risky rename_file via LLM asks confirmation first and does NOT execute prematurely
            bridge.cloud_brain._provider_factory = lambda _c, _k: ToolFakeProvider(  # noqa: SLF001
                "rename_file",
                {"source": str(src_file), "new_name": "Project Plan", "folder": "Desktop"},
            )
            bridge.send_command("rename old notes to project plan")
            for _ in range(60):
                if not bridge.cloud_brain.is_pending():
                    break
                _time.sleep(0.02)

            assert src_file.exists()
            assert not (desktop / "Project_Plan.txt").exists()
            pending = bridge.poll_live_state()["pending_confirm"]
            assert pending is not None
            assert pending["kind"] == "cloud_tool"
            assert "rename_file" in pending["message"]

            # Deny first -> file remains untouched
            bridge.resolve_confirmation(pending["id"], False)
            assert src_file.exists()
            assert not (desktop / "Project_Plan.txt").exists()

            # Request again & approve -> rename executes cleanly via PathGuard
            bridge.send_command("rename old notes to project plan again")
            for _ in range(60):
                if not bridge.cloud_brain.is_pending():
                    break
                _time.sleep(0.02)
            pending2 = bridge.poll_live_state()["pending_confirm"]
            assert pending2 is not None
            bridge.resolve_confirmation(pending2["id"], True)
            assert not src_file.exists()
            assert (desktop / "Project_Plan.txt").exists()
        finally:
            bridge.shutdown()
            bridge.network_guard.uninstall()


def test_stage_b_shrunk_tier0_small_talk_and_offline_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import keyring as kr
    from aide.app import AideBridge
    from aide.services.app_index import IndexedApp

    kr_store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): "test-tier0-key"}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", tmp_path / "runtime.log")

    bridge = AideBridge()
    try:
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)
        bridge.set_setting("cloud_live_web", False)

        # Ensure high-confidence open_app works cleanly with deterministic app index candidate
        calc_app = IndexedApp(
            app_id="calc",
            name="Calculator",
            launch_kind="exe",
            launch_path="calc.exe",
            target_path="calc.exe",
            aliases=["calc"],
        )
        monkeypatch.setattr(
            bridge.app_index,
            "search_candidates",
            lambda q, limit=3: [(calc_app, 100.0)] if "calc" in q.lower() else [(calc_app, 62.0)],
        )
        monkeypatch.setattr(bridge.actions, "open_app", lambda n: f"Opening {n}.")

        class RecordingSmallTalkProvider:
            name = "gemini"
            host = "generativelanguage.googleapis.com"
            last_io_bytes = (40, 60)

            def __init__(self) -> None:
                self.queries: list[str] = []

            def generate(self, system: str, messages: list[dict[str, str]], schema: Any = None) -> dict[str, Any]:
                self.queries.append(messages[-1]["text"])
                return {"spoken": "Happy to help, sir.", "blocks": []}

        rec = RecordingSmallTalkProvider()
        bridge.cloud_brain._provider_factory = lambda _c, _k: rec  # noqa: SLF001

        # Exact Tier 0 fast paths execute synchronously without calling Cloud
        assert "opening calculator" in bridge.brain.handle("open Calculator").lower()
        assert bridge.brain.last_route == "open_app"
        assert "it's " in bridge.brain.handle("what time is it").lower()
        assert bridge.brain.last_route == "get_datetime"
        assert "paused" in bridge.brain.handle("pause the music").lower()
        assert bridge.brain.last_route == "music_control"
        assert "volume" in bridge.brain.handle("turn volume up").lower()
        assert "timer" in bridge.brain.handle("set a 5 minute timer").lower()
        assert "alarm" in bridge.brain.handle("set an alarm for 7 am").lower()

        # Non-fast-path utterances go to the agent when cloud is eligible:
        # vague timer/alarm without numbers, low-confidence open_app, file listing, and small talk!
        for phrase in (
            "set a timer",
            "set an alarm",
            "open unknown xyz tool",
            "list files in documents",
            "thanks",
            "okay",
            "good morning",
        ):
            bridge.brain.handle(phrase)
            assert bridge.brain.last_route == "cloud_pending", f"{phrase!r} did not route to Cloud agent"

        # Offline fallback: when cloud is turned off, small talk uses templates and full NLU returns
        bridge.set_setting("cloud_enabled", False)
        r_thanks = bridge.brain.handle("thanks")
        assert bridge.brain.last_route != "cloud_pending"
        assert "sir" in r_thanks.lower()
        r_morn = bridge.brain.handle("good morning")
        assert "good morning" in r_morn.lower()
        r_timer_ask = bridge.brain.handle("set a timer")
        assert "how long" in r_timer_ask.lower()
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_stage_b_next_collision_regression(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import keyring as kr
    from aide.app import AideBridge

    kr_store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): "test-next-key"}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", tmp_path / "runtime.log")

    bridge = AideBridge()
    try:
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)
        bridge.set_setting("cloud_live_web", False)
        bridge.cloud_brain._provider_factory = lambda _c, _k: type(  # noqa: SLF001
            "TripProv", (), {"last_io_bytes": (50, 90), "generate": lambda self, s, m, sc=None: {"spoken": "5-day Bangladesh trip drafted.", "blocks": []}}
        )()

        # 1. Regression: "plan a four to five day trip to Bangladesh next week" must reach agent, NOT trigger music (idle OR active!)
        bridge.report_music_state("Nothing playing", "", False)
        bridge.brain.handle("plan a four to five day trip to Bangladesh next week")
        assert bridge.brain.last_route == "cloud_pending"

        bridge.report_music_state("Chill Track", "chill", True)
        bridge.brain.handle("plan a four to five day trip to Bangladesh next week")
        assert bridge.brain.last_route == "cloud_pending"
        assert bridge.brain.last_route != "music_control"

        # 2. Long (>3 words) "please skip to the next track now" does NOT fire music next even when active
        bridge.brain.handle("please skip to the next track now")
        assert bridge.brain.last_route == "cloud_pending"

        # 3. Short <=3 words "next" / "next song" fires ONLY when music is active
        bridge.report_music_state("Nothing playing", "", False)
        bridge.brain._music_active_local = False  # noqa: SLF001
        bridge.brain.handle("next song")
        assert bridge.brain.last_route == "cloud_pending"

        bridge.report_music_state("Chill Track", "chill", True)
        r_skip = bridge.brain.handle("next song")
        assert bridge.brain.last_route == "music_control"
        assert "skipped" in r_skip.lower()
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_stage_b_persona_rule7_and_cost_controls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import time as _time
    import keyring as kr
    from aide.app import AideBridge
    from aide.services.cloud_brain import classify_query_tier
    from aide.services.persona import build_system_prompt

    # 1. Persona rule 7 produces draft immediately with reasonable assumptions
    prompt = build_system_prompt(assistant_name="Jarvis", user_title="sir", humor="dry")
    assert "reasonable assumptions" in prompt.lower()
    assert "draft plan immediately" in prompt.lower()
    assert "at most one" in prompt.lower()

    # 2. Query tier classification: light router vs strong planning/research model
    assert classify_query_tier("thanks") == "router"
    assert classify_query_tier("hello Jarvis") == "router"
    assert classify_query_tier("plan a four to five day trip to Bangladesh next week") == "strong"
    assert classify_query_tier("compare Python and Rust for CLI tools") == "strong"

    kr_store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): "test-cost-key"}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", tmp_path / "runtime.log")

    bridge = AideBridge()
    try:
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)
        bridge.set_setting("cloud_live_web", False)

        models_seen: list[str] = []

        def factory(eff_cfg: dict[str, Any], _key: str) -> Any:
            mdl = str(eff_cfg.get("cloud", {}).get("model", ""))
            models_seen.append(mdl)
            return type(
                "TierProv",
                (),
                {
                    "last_io_bytes": (40, 80),
                    "generate": lambda self, s, m, sc=None: {"spoken": f"Answered with {mdl}.", "blocks": []},
                },
            )()

        bridge.cloud_brain._provider_factory = factory  # noqa: SLF001

        # Light model used for small talk / simple chat
        bridge.send_command("thanks")
        for _ in range(50):
            if not bridge.cloud_brain.is_pending():
                break
            _time.sleep(0.02)
        assert models_seen[-1] == "gemini-3.5-flash-lite"

        # Strong model used for planning / research
        bridge.send_command("plan a 3-day trip to Japan")
        for _ in range(50):
            if not bridge.cloud_brain.is_pending():
                break
            _time.sleep(0.02)
        assert models_seen[-1] == "gemini-3.6-flash"

        # Cache hit serves identical repeat without calling provider or consuming quota
        used_before_cache = bridge.audit.get_cloud_daily_count()
        calls_before_cache = len(models_seen)
        bridge.send_command("plan a 3-day trip to Japan")
        assert not bridge.cloud_brain.is_pending()
        assert len(models_seen) == calls_before_cache
        assert bridge.audit.get_cloud_daily_count() == used_before_cache
        assert bridge.poll_live_state()["cloud_result"]["cached"] is True

        # Daily request cap enforces cap AND falls back gracefully to Tier 0 offline NLU when reached
        bridge.cfg["cloud"]["daily_request_cap"] = used_before_cache
        # Tier 0 / NLU command ("thanks") still works via offline fallback!
        fallback_reply = bridge.brain.handle("thanks")
        assert "sir" in fallback_reply.lower()
        assert bridge.brain.last_route != "cloud_cap"
        # Non-NLU cloud query hits daily limit cleanly
        cap_reply = bridge.brain.handle("explain dark matter")
        assert "daily request limit reached" in cap_reply.lower()
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_group1_cloud_reliability_fallback_escalation_and_no_chat_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import time as _time
    import keyring as kr
    from aide.app import AideBridge
    from aide.services.cloud_brain import classify_query_tier, is_tool_intent_mismatch
    from aide.services.cloud_llm import CloudRateLimitError, CloudTimeoutError, CloudTransientError

    # 1. Strong tier keywords & strong_model/strong_timeout_sec defaults
    for q in (
        "what is the difference between SSD and HDD",
        "Python vs Rust",
        "cats versus dogs",
        "explain gravity",
        "plan my week",
        "research quantum sensors",
        "pros and cons of remote work",
    ):
        assert classify_query_tier(q) == "strong", f"Expected strong tier for {q!r}"

    kr_store: dict[tuple[str, str], str] = {("AIDE", "gemini_api_key"): "test-g1-key"}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    runtime_log = tmp_path / "runtime.log"
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", runtime_log)

    cfg = config.load()
    assert cfg["cloud"]["strong_model"] == "gemini-3.6-flash"
    assert int(cfg["cloud"]["strong_timeout_sec"]) == 30

    bridge = AideBridge()
    try:
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)
        bridge.set_setting("cloud_live_web", False)

        # 2. Startup probe runs asynchronously without blocking and uses a short timeout (<= 4s)
        probe_timeouts: list[float] = []
        bridge.cloud_brain._provider_factory = lambda eff_c, _k: (  # noqa: SLF001
            probe_timeouts.append(float(eff_c["cloud"]["timeout_sec"]))
            or type(
                "SlowProbe",
                (),
                {
                    "last_io_bytes": (16, 20),
                    "generate": lambda self, s, m, sc=None: (_time.sleep(0.15) or {"spoken": "OK", "blocks": []}),
                },
            )()
        )
        t_bg0 = _time.perf_counter()
        assert bridge.run_startup_cloud_probe(async_run=True) is None
        assert (_time.perf_counter() - t_bg0) < 0.1
        for _ in range(40):
            if bridge.cloud_brain.get_startup_probe() is not None:
                break
            _time.sleep(0.02)
        assert probe_timeouts and probe_timeouts[-1] <= 4.0

        # 3. Ordered fallback chain strong -> router on 503, 429, and timeout; logs answered model
        seen_calls: list[tuple[str, float]] = []
        for mode_err in (
            CloudTransientError("HTTP 503 overloaded"),
            CloudRateLimitError("HTTP 429"),
            CloudTimeoutError("timed out"),
        ):
            seen_calls.clear()

            def fb_factory(eff_c: dict[str, Any], _k: str, err=mode_err) -> Any:
                mdl = str(eff_c["cloud"]["model"])
                tout = float(eff_c["cloud"]["timeout_sec"])
                seen_calls.append((mdl, tout))

                class ChainProv:
                    last_io_bytes = (40, 80)

                    def generate(self, system: str, messages: list[dict[str, str]], schema: Any = None) -> dict[str, Any]:
                        if mdl == "gemini-3.6-flash":
                            raise err
                        return {"spoken": f"Recovered via {mdl}.", "blocks": []}

                return ChainProv()

            bridge.cloud_brain._provider_factory = fb_factory  # noqa: SLF001
            bridge.send_command("compare electric vs hybrid cars")
            for _ in range(60):
                if not bridge.cloud_brain.is_pending():
                    break
                _time.sleep(0.02)
            assert seen_calls == [("gemini-3.6-flash", 30.0), ("gemini-3.5-flash-lite", 20.0)]
            snap = bridge.poll_live_state()["cloud_result"]
            assert snap is not None
            assert snap["model"] == "gemini-3.5-flash-lite"
            assert snap["fallback_from"] == "gemini-3.6-flash"
            assert "fallback_from=gemini-3.6-flash" in runtime_log.read_text(encoding="utf-8")

        # 4. Router tool-intent mismatch detection & escalation to strong tier (never runs wrong tool)
        assert is_tool_intent_mismatch("play_music", "Can you tell me the features between Spotify and Apple Music?")
        assert not is_tool_intent_mismatch("play_music", "Play some chill songs")
        assert not is_tool_intent_mismatch("play_music", "Jarvis plays some songs.")
        assert not is_tool_intent_mismatch("play_music", "Playing music")
        assert not is_tool_intent_mismatch("open_app", "Jarvis opens Calculator.")

        played_cmds: list[Any] = []
        bridge.brain._on_music_command = lambda *a: played_cmds.append(a)  # noqa: SLF001
        esc_models: list[str] = []

        def mismatch_factory(eff_c: dict[str, Any], _k: str) -> Any:
            mdl = str(eff_c["cloud"]["model"])
            esc_models.append(mdl)

            class EscProv:
                last_io_bytes = (60, 100)

                def generate(self, system: str, messages: list[dict[str, str]], schema: Any = None) -> dict[str, Any]:
                    return {"spoken": f"Strong comparison from {mdl}.", "blocks": []}

                def generate_with_tools(self, system, messages, *, tools=None, tool_executor=None, schema=None, max_iterations=4):
                    if mdl == "gemini-3.5-flash-lite" and tool_executor is not None:
                        tool_executor("play_music", {"query": "Spotify"})
                    return {"spoken": f"Comparison delivered by {mdl}.", "blocks": []}

            return EscProv()

        bridge.cloud_brain._provider_factory = mismatch_factory  # noqa: SLF001
        # Query without strong keyword ("features of Spotify and Apple Music") starts on router, tries play_music -> escalates to strong
        bridge.send_command("Show Spotify and Apple Music features")
        for _ in range(60):
            if not bridge.cloud_brain.is_pending():
                break
            _time.sleep(0.02)
        assert esc_models == ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
        assert played_cmds == []  # Unintended play_music was NEVER executed!
        assert bridge.poll_live_state()["cloud_result"]["model"] == "gemini-3.6-flash"

        # 4b. Escalation extends hard deadline beyond short router timeout
        bridge.cfg["cloud"]["timeout_sec"] = 1.0
        bridge.cfg["cloud"]["strong_timeout_sec"] = 5.0
        esc_models.clear()
        def slow_strong_factory(eff_c: dict[str, Any], _k: str) -> Any:
            mdl = str(eff_c["cloud"]["model"])
            esc_models.append(mdl)

            class SlowEscProv:
                last_io_bytes = (60, 100)
                def generate(self, system, messages, schema=None):
                    return {"spoken": f"Recovered cleanly on {mdl}.", "blocks": []}
                def generate_with_tools(self, system, messages, *, tools=None, tool_executor=None, schema=None, max_iterations=4):
                    if mdl == "gemini-3.5-flash-lite" and tool_executor is not None:
                        tool_executor("play_music", {"query": "Spotify"})
                    else:
                        _time.sleep(1.2)  # Longer than router's 1.0s timeout, well within strong 5.0s deadline
                    return {"spoken": f"Done on {mdl}.", "blocks": []}
            return SlowEscProv()

        bridge.cloud_brain._provider_factory = slow_strong_factory  # noqa: SLF001
        bridge.send_command("Show Spotify and Apple Music pricing")
        for _ in range(80):
            if not bridge.cloud_brain.is_pending():
                break
            _time.sleep(0.05)
        assert esc_models == ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
        assert bridge.poll_live_state()["cloud_result"]["model"] == "gemini-3.6-flash"
        bridge.cfg["cloud"]["timeout_sec"] = 20
        bridge.cfg["cloud"]["strong_timeout_sec"] = 30

        # 5. Jokes, small talk, and open-ended chat are NEVER cached + recent replies injected into prompt
        prompts_seen: list[str] = []
        joke_n = {"i": 0}

        def chat_factory(_eff_c: dict[str, Any], _k: str) -> Any:
            class ChatProv:
                last_io_bytes = (50, 90)

                def generate(self, system: str, messages: list[dict[str, str]], schema: Any = None) -> dict[str, Any]:
                    prompts_seen.append(system)
                    joke_n["i"] += 1
                    return {"spoken": f"Unique joke #{joke_n['i']} for you, sir.", "blocks": []}

            return ChatProv()

        bridge.cloud_brain._provider_factory = chat_factory  # noqa: SLF001
        bridge.send_command("tell me a joke")
        for _ in range(50):
            if not bridge.cloud_brain.is_pending():
                break
            _time.sleep(0.02)
        assert "Unique joke #1" in bridge.poll_live_state()["cloud_result"]["spoken"]

        bridge.send_command("tell me a joke")
        for _ in range(50):
            if not bridge.cloud_brain.is_pending():
                break
            _time.sleep(0.02)
        # Never served from cache -> second provider call ran AND saw previous joke in system prompt!
        assert "Unique joke #2" in bridge.poll_live_state()["cloud_result"]["spoken"]
        assert bridge.poll_live_state()["cloud_result"]["cached"] is False
        assert "Unique joke #1 for you, sir." in prompts_seen[-1]

        # Small talk / open-ended chat also never cached
        for _ in range(2):
            bridge.send_command("how are you today")
            for _ in range(50):
                if not bridge.cloud_brain.is_pending():
                    break
                _time.sleep(0.02)
            assert bridge.poll_live_state()["cloud_result"]["cached"] is False
        assert joke_n["i"] == 4
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()















