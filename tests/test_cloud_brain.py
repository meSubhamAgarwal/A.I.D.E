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
    assert cloud["model"] == ""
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

    assert "ORA" in p_dry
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

        # Enable cloud & turn off offline mode & set model & cap=2
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("cloud_enabled", True)
        bridge.set_setting("cloud_model", "gemini-2.5-flash")
        bridge.cfg["cloud"]["daily_request_cap"] = 2
        bridge.cfg["files"]["allowed_roots"] = [str(docs_dir)]
        bridge.path_guard.set_allowed_roots([docs_dir])

        # Read a private local file first via Tier 0; subsequent cloud call MUST NOT leak file contents!
        file_reply = bridge.brain.handle("read file secret.txt")
        assert "TOP_SECRET_LOCAL_FILE_CONTENT" in file_reply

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
        assert s0["cloud_model"] == "gemini-3.5-flash-lite"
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
    ve._dispatch_transcript("Hi ORA. On it, boss. Right on schedule, boss. Shall we crack on with something productive?")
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
        brain.handle("ORA.")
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

            # 3. Voice/text command "save all that in a document and store it on desktop" writes smart-named file to Desktop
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












