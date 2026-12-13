/* AIDE Frontend Controller (no eval, strict pywebview.api calls, pauses when hidden) */
(function () {
  let brainCanvas = null;
  let currentView = "home";
  let currentAuditCategory = "all";
  let allApps = [];
  let pollTimer = null;
  let lastTranscriptSeq = -1;
  let lastCloudResultSeq = -1;
  let activeConfirmId = null;
  let lastAlarmsRefresh = 0;
  let leafletMap = null;
  let osmLayer = null;
  let lastSettingsSnapshot = null;
  let musicTracks = [];
  let musicQueue = [];
  let musicQueueIdx = -1;
  let musicShuffle = false;
  let currentMoodFilter = "all";
  let lastMusicSeq = 0;
  let userMusicVolume = 0.8;
  let assistantName = "Assistant";
  let lastTtsDefault = "Offline voice check. Systems are ready.";

  function applyAssistantBranding(name) {
    const clean = String(name || "").trim() || "Assistant";
    if (clean === assistantName && qs("brand-name-text") && qs("brand-name-text").textContent === clean) {
      return;
    }
    assistantName = clean;
    document.title = `${clean} — Local Personal Assistant`;
    if (qs("brand-name-text")) qs("brand-name-text").textContent = clean;
    if (qs("cmd-input")) {
      qs("cmd-input").placeholder = `Ask ${clean}... e.g. 'open calculator', 'what time is it' (Ctrl+F1 to speak)`;
    }
    if (qs("ram-budget-label")) qs("ram-budget-label").textContent = `${clean} Budget`;
    if (qs("vdiag-sens-prefix")) qs("vdiag-sens-prefix").textContent = `"${clean}" Wake Sensitivity`;
    if (qs("set-wake-title")) qs("set-wake-title").textContent = `Offline Wake Word ("${clean}")`;
    if (qs("set-speak-typed-desc")) qs("set-speak-typed-desc").textContent = `Also read ${clean}'s replies aloud when you type a command.`;
    const ttsIn = qs("vdiag-tts-input");
    const nextDefault = `${clean} offline voice check. Systems are ready.`;
    if (ttsIn && (!ttsIn.value || ttsIn.value === lastTtsDefault)) {
      ttsIn.value = nextDefault;
    }
    lastTtsDefault = nextDefault;
  }

  function api() {
    return window.pywebview && window.pywebview.api;
  }

  function qs(id) {
    return document.getElementById(id);
  }

  function switchView(name) {
    currentView = name;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === name);
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${name}`);
    });
    if (api() && api().set_map_view_active) {
      api().set_map_view_active(name === "map");
    }
    if (name === "map") syncMapState(lastSettingsSnapshot);
    if (name === "tasks") loadApps();
    if (name === "calendar") loadCalendar();
    if (name === "alarms") loadAlarmsTimers();
    if (name === "music") loadMusic(false);
    if (name === "files") loadFolder(null);
    if (name === "voice") loadVoiceDiagnostics(true);
    if (name === "security") loadAudit();
    if (name === "settings") loadSettingsInfo();
  }

  function formatBytes(bytes) {
    if (!bytes) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function renderTranscript(items) {
    const list = qs("transcript-list");
    qs("transcript-count").textContent = `${items.length} turns`;
    if (!items.length) {
      list.innerHTML = "";
      const empty = document.createElement("div");
      empty.className = "transcript-empty";
      empty.textContent = `Say "${assistantName}", press Ctrl+F1, or type a command above.`;
      list.appendChild(empty);
      return;
    }
    list.innerHTML = "";
    items.forEach((turn) => {
      const div = document.createElement("div");
      div.className = `turn-item ${turn.who === "You" ? "you" : "aide"}`;
      const whoEl = document.createElement("div");
      whoEl.className = "turn-who";
      whoEl.textContent = `${turn.who} • ${turn.time}`;
      const txtEl = document.createElement("div");
      txtEl.className = "turn-text";
      txtEl.textContent = turn.text;
      div.appendChild(whoEl);
      div.appendChild(txtEl);
      list.appendChild(div);
    });
    list.scrollTop = list.scrollHeight;
  }

  let showResultsPanel = true;

  function renderCloudResult(result) {
    const card = qs("home-results-card");
    const qLbl = qs("results-query-label");
    const meta = qs("results-meta-chip");
    const host = qs("home-results-host");
    if (!card || !host) return;
    if (!showResultsPanel || !result || !Array.isArray(result.blocks) || !result.blocks.length) {
      if (meta) meta.textContent = "Idle";
      card.classList.add("hidden");
      while (host.firstChild) host.removeChild(host.firstChild);
      return;
    }
    if (qLbl) qLbl.textContent = result.query ? `Query: "${result.query}"` : "Cloud Brain Analysis";
    if (meta) {
      const prov = result.provider || "gemini";
      const ms = result.duration_ms ? ` • ${result.duration_ms} ms` : "";
      const savedTag = result.saved_name ? ` • Saved: ${result.saved_name}` : "";
      meta.textContent = `${prov}${ms}${savedTag}`;
    }
    if (window.AideResultsRenderer) {
      window.AideResultsRenderer.renderResultInto(host, result);
    }
    card.classList.remove("hidden");
  }

  function updateGauges(stats) {
    if (!stats) return;
    const cpu = Math.max(0, Math.min(100, Number(stats.cpu_percent) || 0));
    const ram = Math.max(0, Math.min(100, Number(stats.ram_percent) || 0));

    // Semicircle path length ~220
    const arcLen = 220;
    qs("cpu-arc-fill").style.strokeDashoffset = String(arcLen - (arcLen * cpu) / 100);
    qs("cpu-pct-text").textContent = `${Math.round(cpu)}%`;
    qs("cpu-cores-chip").textContent = `${stats.cpu_cores || "-"} cores`;

    // Circle circumference 2*pi*34 = 213.6
    const ringLen = 213.6;
    qs("ram-ring-fill").style.strokeDashoffset = String(ringLen - (ringLen * ram) / 100);
    qs("ram-pct-text").textContent = `${Math.round(ram)}%`;
    qs("ram-gb-text").textContent = `${stats.ram_used_gb} / ${stats.ram_total_gb} GB`;
    qs("aide-ram-text").textContent = `${stats.aide_ram_mb} MB / 600 MB`;
    qs("sidebar-ram-text").textContent = `${assistantName} ${stats.aide_ram_mb} MB`;
  }

  function applyLiveState(data) {
    if (!data) return;
    if (data.settings && data.settings.assistant_name) {
      applyAssistantBranding(data.settings.assistant_name);
    }
    if (data.datetime) {
      qs("home-clock").textContent = data.datetime.time;
      qs("home-date").textContent = data.datetime.date;
      qs("home-day-chip").textContent = data.datetime.day;
    }
    if (data.stats) updateGauges(data.stats);

    const micMuted = Boolean(data.settings && data.settings.mic_muted);
    const vState = micMuted
      ? "muted"
      : (data.cloud_pending && (data.voice_state || "idle") === "idle"
          ? "thinking"
          : (data.voice_state || "idle"));
    const vLevel = Number(data.mic_level) || 0;
    qs("brain-state-label").textContent = vState.toUpperCase();
    const dot = qs("brain-state-dot");
    dot.className = `pulse-dot ${vState}`;
    if (brainCanvas) brainCanvas.setState(vState === "muted" ? "idle" : vState, vLevel);

    // Audio ducking: lower background music while listening/thinking/speaking, restore when idle
    const audio = audioEl();
    if (audio) {
      const targetVol = vState === "idle" ? userMusicVolume : userMusicVolume * 0.15;
      if (Math.abs(audio.volume - targetVol) > 0.01) {
        audio.volume = Math.max(0, Math.min(1, targetVol));
      }
    }

    if (Array.isArray(data.transcript)) {
      const seq = data.transcript_seq !== undefined ? data.transcript_seq : data.transcript.length;
      if (seq !== lastTranscriptSeq) {
        lastTranscriptSeq = seq;
        renderTranscript(data.transcript);
      }
    }

    if (data.settings && data.settings.cloud_results_enabled !== undefined) {
      showResultsPanel = Boolean(data.settings.cloud_results_enabled);
    }
    if (data.cloud_result_seq !== undefined && data.cloud_result_seq !== lastCloudResultSeq) {
      lastCloudResultSeq = data.cloud_result_seq;
      renderCloudResult(data.cloud_result);
    }
    if (data.cloud_pending && qs("results-meta-chip")) {
      qs("results-meta-chip").textContent = "Thinking...";
    }

    if (data.settings) {
      lastSettingsSnapshot = data.settings;
      const offline = Boolean(data.settings.offline_mode);
      const tilesOn = Boolean(data.settings.map_tiles_enabled);
      const pill = qs("sidebar-offline-pill");
      pill.querySelector(".dot").className = `dot ${offline ? "dot-ok" : "dot-warn"}`;
      qs("sidebar-offline-label").textContent = offline ? "Offline Locked" : "Tiles Permitted";
      qs("wake-status-chip").textContent = micMuted
        ? "Mic: MUTED"
        : (data.settings.wake_word_enabled
            ? `Wake: "${assistantName}" • Ctrl+F1`
            : "Wake: Off • Ctrl+F1");
      if (qs("mute-badge-chip")) {
        qs("mute-badge-chip").classList.toggle("hidden", !micMuted);
      }
      if (qs("mute-mic-btn")) {
        qs("mute-mic-btn").classList.toggle("mute-active", micMuted);
        if (qs("mute-mic-btn-label")) {
          qs("mute-mic-btn-label").textContent = micMuted ? "Muted" : "Mute Mic";
        }
      }
      if (qs("live-mode-btn")) {
        const liveOn = Boolean(data.settings.live_mode_enabled) && !micMuted;
        qs("live-mode-btn").classList.toggle("live-active", liveOn);
        qs("live-mode-btn").disabled = micMuted;
        if (qs("live-mode-btn-label")) {
          qs("live-mode-btn-label").textContent = liveOn ? "Live • On" : "Live Talk";
        }
      }
      if (qs("ptt-btn")) {
        qs("ptt-btn").disabled = micMuted;
      }

      qs("sec-offline-toggle").checked = offline;
      qs("set-offline-toggle").checked = offline;
      qs("set-wake-toggle").checked = Boolean(data.settings.wake_word_enabled);
      qs("set-tts-toggle").checked = Boolean(data.settings.tts_enabled);
      qs("set-speak-typed-toggle").checked = Boolean(data.settings.speak_typed_replies);
      qs("set-llm-toggle").checked = Boolean(data.settings.llm_enabled);
      if (qs("set-cloud-toggle")) qs("set-cloud-toggle").checked = Boolean(data.settings.cloud_enabled);
      showResultsPanel = Boolean(data.settings.cloud_results_enabled);
      if (qs("set-cloud-results-toggle")) qs("set-cloud-results-toggle").checked = showResultsPanel;
      if (qs("set-cloud-live-toggle")) qs("set-cloud-live-toggle").checked = Boolean(data.settings.cloud_live_web_enabled);
      if (!showResultsPanel && qs("home-results-card")) qs("home-results-card").classList.add("hidden");
      if (qs("cloud-key-status")) {
        const hasKey = Boolean(data.settings.cloud_key_saved);
        const keyChip = qs("cloud-key-status");
        keyChip.textContent = hasKey ? "key saved: yes" : "key saved: no";
        keyChip.classList.toggle("chip-ok", hasKey);
        keyChip.classList.toggle("chip-warn", !hasKey);
      }
      if (qs("set-cloud-key-input")) {
        qs("set-cloud-key-input").placeholder = data.settings.cloud_key_saved
          ? "Key saved in Windows Credential Manager (paste to replace)"
          : "Paste Gemini API key (write-only)";
      }
      if (qs("home-cloud-chip")) {
        const chip = qs("home-cloud-chip");
        const used = Number(data.settings.cloud_daily_used ?? 0);
        const cap = Number(data.settings.cloud_daily_cap ?? 200);
        const state = data.settings.cloud_status_state || (data.settings.cloud_connected ? "connected" : "disabled");
        const lastErr = data.settings.cloud_last_error;
        chip.classList.remove("chip-ok", "chip-warn");
        if (state === "connected") {
          chip.textContent = `Gemini: Connected (${used}/${cap})`;
          chip.classList.add("chip-ok");
        } else if (state === "quota_low") {
          chip.textContent = `Gemini: Quota Low (${used}/${cap})`;
          chip.classList.add("chip-warn");
        } else if (state === "quota_reached") {
          chip.textContent = `Gemini: Quota Full (${used}/${cap})`;
          chip.classList.add("chip-warn");
        } else if (state === "error") {
          const cat = lastErr && lastErr.category ? lastErr.category : "error";
          chip.textContent = `Gemini: Error (${cat}) • ${used}/${cap}`;
          chip.classList.add("chip-warn");
        } else if (state === "offline_mode") {
          chip.textContent = `Gemini: Offline Mode (${used}/${cap})`;
          chip.classList.add("chip-warn");
        } else if (state === "key_missing") {
          chip.textContent = `Gemini: Key Missing (${used}/${cap})`;
          chip.classList.add("chip-warn");
        } else {
          chip.textContent = `Gemini: Off (${used}/${cap})`;
        }
      }
      if (qs("cloud-ready-status")) {
        const hasKey = Boolean(data.settings.cloud_key_saved);
        const cOn = Boolean(data.settings.cloud_enabled);
        const mdl = data.settings.cloud_model || "gemini-3.8-flash";
        const mdlSrc = data.settings.cloud_model_source || "default";
        const state = data.settings.cloud_status_state || "disabled";
        const lastErr = data.settings.cloud_last_error;
        let statusLine = "";
        if (!cOn) statusLine = `Cloud Brain is OFF (model: ${mdl}, source: ${mdlSrc}).`;
        else if (offline) statusLine = "Action needed: Turn Offline Mode OFF so Gemini can connect.";
        else if (!hasKey) statusLine = "Action needed: Paste your Gemini API key and click Save.";
        else if (state === "quota_reached") statusLine = "Daily request limit reached; offline Tier 0 fallback active.";
        else if (state === "error" && lastErr) statusLine = `Last cloud error [${lastErr.category}]: ${lastErr.message}`;
        else if (state === "quota_low") statusLine = `Connected — Gemini (${mdl}, from ${mdlSrc}) • Quota running low.`;
        else statusLine = `Connected — Gemini (${mdl}, from ${mdlSrc}) is active.`;
        qs("cloud-ready-status").textContent = statusLine;
      }
      if (qs("cloud-usage-chip")) {
        const used = Number(data.settings.cloud_daily_used ?? 0);
        const cap = Number(data.settings.cloud_daily_cap ?? 200);
        qs("cloud-usage-chip").textContent = `Today: ${used} / ${cap}`;
      }
      if (qs("set-cloud-humor-select") && document.activeElement !== qs("set-cloud-humor-select")) {
        qs("set-cloud-humor-select").value = data.settings.cloud_humor || "dry";
      }
      qs("set-map-tiles-toggle").checked = tilesOn;
      qs("map-tiles-toggle").checked = tilesOn;

      // Update Home Map Preview card
      const mapPermitted = !offline && tilesOn;
      qs("home-map-chip").textContent = mapPermitted ? "Ready" : "Disabled";
      qs("home-map-label").textContent = mapPermitted ? "Open Dark Map" : "Offline map disabled";
      qs("home-map-sub").textContent = mapPermitted
        ? "Click to open Map view (tiles load only while Map is open)"
        : offline
          ? "Offline Mode kill switch is active"
          : "Enable OpenStreetMap tiles in Settings or Map";

      if (currentView === "map") {
        syncMapState(data.settings);
      }
    }

    if (data.next_alarm) {
      qs("home-next-alarm").textContent = data.next_alarm.title || "None scheduled";
      qs("home-next-alarm-sub").textContent = data.next_alarm.sub || "";
      qs("home-alarm-chip").textContent = data.next_alarm.kind === "none" ? "Idle" : data.next_alarm.kind.toUpperCase();
    }

    if (data.next_event) {
      qs("home-next-event").textContent = data.next_event.title || "No upcoming events";
      qs("home-next-event-sub").textContent = data.next_event.sub || "";
      qs("home-cal-chip").textContent = `${data.next_event.count ?? 0} upcoming`;
    }

    const banner = qs("alert-banner");
    if (data.active_alert) {
      qs("alert-banner-title").textContent = (data.active_alert.kind || "alert").toUpperCase();
      qs("alert-banner-msg").textContent = data.active_alert.label || data.active_alert.message || "";
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    const modal = qs("confirm-modal");
    if (data.pending_confirm) {
      activeConfirmId = data.pending_confirm.id;
      qs("confirm-title").textContent = data.pending_confirm.title || "Confirm Action";
      qs("confirm-message").textContent = data.pending_confirm.message || "";
      modal.classList.remove("hidden");
    } else {
      activeConfirmId = null;
      modal.classList.add("hidden");
    }

    const mathCard = qs("math-result-card");
    if (mathCard) {
      if (data.last_math && data.last_math.formatted) {
        qs("math-result-expr").textContent = data.last_math.expression || "Math";
        qs("math-result-value").textContent = data.last_math.formatted;
        mathCard.classList.remove("hidden");
      } else {
        mathCard.classList.add("hidden");
      }
    }

    if (data.navigate_to) {
      switchView(data.navigate_to);
    }

    if (currentView === "alarms" && api() && (Date.now() - lastAlarmsRefresh >= 1000)) {
      lastAlarmsRefresh = Date.now();
      loadAlarmsTimers();
    }

    if (currentView === "voice" && api()) {
      loadVoiceDiagnostics(false);
    }

    if (data.music_command && data.music_command.seq > lastMusicSeq) {
      lastMusicSeq = data.music_command.seq;
      handleMusicCommand(data.music_command);
    }
  }

  async function pollOnce() {
    if (document.hidden || !api()) return;
    try {
      const data = await api().poll_live_state();
      applyLiveState(data);
    } catch (_) {
      // Ignore transient poll error while shutting down
    }
  }

  async function sendCommand() {
    const input = qs("cmd-input");
    const text = input.value.trim();
    if (!text || !api()) return;
    input.value = "";
    const res = await api().send_command(text);
    applyLiveState(res);
  }

  async function loadApps(forceRebuild = false) {
    if (!api()) return;
    const res = await api().list_apps(forceRebuild);
    allApps = res.apps || [];
    renderQuickFolders(res.roots || []);
    renderApps(allApps);
  }

  function renderQuickFolders(roots) {
    const row = qs("quick-folders-row");
    row.innerHTML = "";
    roots.forEach((rootPath) => {
      const btn = document.createElement("button");
      btn.className = "btn-secondary";
      const label = rootPath.split(/[\\/]/).filter(Boolean).pop() || rootPath;
      btn.textContent = `Open ${label}`;
      btn.addEventListener("click", async () => {
        const res = await api().send_command(`open folder ${label}`);
        applyLiveState(res);
      });
      row.appendChild(btn);
    });
  }

  function renderApps(apps) {
    const q = (qs("app-search").value || "").trim().toLowerCase();
    const grid = qs("apps-grid");
    grid.innerHTML = "";
    const filtered = q ? apps.filter((a) => a.name.toLowerCase().includes(q)) : apps;
    filtered.forEach((app) => {
      const btn = document.createElement("button");
      btn.className = "app-card";
      const nameEl = document.createElement("div");
      nameEl.className = "app-card-name";
      nameEl.textContent = app.name;
      const kindEl = document.createElement("div");
      kindEl.className = "app-card-kind";
      kindEl.textContent = app.target || app.launch_kind;
      btn.appendChild(nameEl);
      btn.appendChild(kindEl);
      btn.addEventListener("click", async () => {
        const res = await api().launch_app(app.id);
        applyLiveState(res);
      });
      grid.appendChild(btn);
    });
  }

  async function loadFolder(path) {
    if (!api()) return;
    const res = await api().list_folder(path);
    const list = qs("files-list");
    list.innerHTML = "";
    if (res.error) {
      qs("files-current-path").textContent = res.error;
      return;
    }
    qs("files-current-path").textContent = res.current || "Allowed Roots";
    (res.items || []).forEach((item) => {
      const btn = document.createElement("button");
      btn.className = "file-row";
      const left = document.createElement("span");
      left.textContent = item.is_dir ? `[Folder] ${item.name}` : item.name;
      const right = document.createElement("span");
      right.className = "card-sub";
      right.textContent = item.is_dir ? "Open" : formatBytes(item.size);
      btn.appendChild(left);
      btn.appendChild(right);
      btn.addEventListener("click", () => {
        if (item.is_dir) {
          loadFolder(item.path);
        } else {
          readFile(item.path);
        }
      });
      list.appendChild(btn);
    });
  }

  async function readFile(path) {
    if (!api()) return;
    const res = await api().read_file(path);
    qs("file-preview-name").textContent = res.name || "READ-ONLY PREVIEW";
    qs("file-preview-body").textContent = res.error || res.content || "";
  }

  async function loadAudit() {
    if (!api()) return;
    const cat = currentAuditCategory === "all" ? null : currentAuditCategory;
    const res = await api().get_audit(cat);
    const counts = res.counts || {};
    qs("sec-blocked-net").textContent = String(counts.blocked_network ?? 0);
    qs("sec-blocked-act").textContent = String(counts.blocked_actions ?? 0);
    const guard = res.guard || {};
    qs("sec-guard-status").textContent = guard.offline_mode ? "Offline Locked" : "Active (Restricted)";

    const tbody = qs("audit-tbody");
    tbody.innerHTML = "";
    (res.events || []).forEach((ev) => {
      const tr = document.createElement("tr");
      const dt = new Date((ev.ts || 0) * 1000).toLocaleTimeString();
      const cols = [dt, ev.category, ev.action, ev.target, ev.status, ev.details];
      cols.forEach((val, idx) => {
        const td = document.createElement("td");
        if (idx === 4) {
          const span = document.createElement("span");
          span.className = `badge-status badge-${val}`;
          span.textContent = val;
          td.appendChild(span);
        } else {
          td.textContent = String(val ?? "");
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  async function loadSettingsInfo() {
    if (!api()) return;
    const box = qs("settings-info-kv");
    box.innerHTML = "";
    const rows = [];
    if (api().get_effective_config) {
      const eff = await api().get_effective_config();
      rows.push(["Config Precedence", eff.precedence || "settings.json > config.toml > defaults"]);
      (eff.items || []).forEach((item) => {
        const val = Array.isArray(item.value) ? item.value.join(", ") || "(empty)" : String(item.value ?? "");
        rows.push([item.key, `${val}  [source: ${item.source}]`]);
      });
    } else {
      const data = await api().poll_live_state();
      const s = data.settings || {};
      rows.push(
        ["Speech-to-Text Model", `${s.stt_model || "small"} (offline)`],
        ["Allowed Folders", (s.allowed_roots || []).join(", ")],
        ["Max File Read Size", `${s.max_read_bytes || 65536} bytes`],
        ["Cloud Brain", s.cloud_enabled ? `${s.cloud_provider || "gemini"} (${s.cloud_model || "unset"})` : "Disabled"],
        ["Cloud API Key", s.cloud_key_saved ? "key saved: yes" : "key saved: no"],
      );
    }
    rows.forEach(([k, v]) => {
      const kEl = document.createElement("div");
      kEl.className = "detail-k";
      kEl.textContent = k;
      const vEl = document.createElement("div");
      vEl.textContent = v;
      box.appendChild(kEl);
      box.appendChild(vEl);
    });
  }

  async function loadVoiceDiagnostics(includeDevices = false) {
    if (!api()) return;
    const res = await api().get_voice_diagnostics(Boolean(includeDevices));
    const d = res.diag || {};
    if (Array.isArray(res.devices)) {
      const sel = qs("vdiag-device-select");
      sel.innerHTML = "";
      res.devices.forEach((dev) => {
        const opt = document.createElement("option");
        opt.value = String(dev.index);
        opt.textContent = dev.name;
        if (Number(dev.index) === Number(d.mic_device_index)) opt.selected = true;
        sel.appendChild(opt);
      });
    }
    if (Array.isArray(res.voices)) {
      const vsel = qs("vdiag-tts-select");
      vsel.innerHTML = "";
      res.voices.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.name;
        if (v.id === (d.tts_voice || "")) opt.selected = true;
        vsel.appendChild(opt);
      });
    }

    qs("vdiag-mic-status").textContent = d.mic_status || "--";
    const micLow = (d.mic_device_name || "").toLowerCase();
    if (micLow.includes("headset") || micLow.includes("hands-free")) {
      qs("vdiag-err-chip").textContent = "BT Call Mode active (switch mic to System Default for clear music)";
    } else {
      qs("vdiag-err-chip").textContent = d.last_error || d.last_tts_error || "No errors";
    }
    const lvl = Math.max(0, Math.min(1, Number(d.mic_level) || 0));
    qs("vdiag-level-bar").style.width = `${Math.round(lvl * 100)}%`;
    qs("vdiag-level-val").textContent = `Level: ${lvl.toFixed(2)}`;
    qs("vdiag-peak-val").textContent = `Peak: ${(Number(d.peak_level) || 0).toFixed(2)}`;
    qs("vdiag-thresh-slider").value = String(d.speech_threshold ?? 0.014);
    qs("vdiag-thresh-label").textContent = Number(d.speech_threshold ?? 0.014).toFixed(3);
    qs("vdiag-sens-slider").value = String(d.wake_sensitivity ?? 0.68);
    qs("vdiag-sens-label").textContent = Number(d.wake_sensitivity ?? 0.68).toFixed(2);
    if (d.stt_model) qs("vdiag-stt-select").value = d.stt_model;
    qs("vdiag-wake-count").textContent = `${d.wake_count ?? 0} triggers`;
    qs("vdiag-last-wake").textContent = d.last_wake_text || "--";
    qs("vdiag-last-stt").textContent = d.last_stt_text || "--";
    qs("vdiag-stt-ms").textContent = d.last_stt_ms ? `${d.last_stt_ms} ms` : "--";
    qs("vdiag-tts-ms").textContent = d.last_tts_ms
      ? `${d.last_tts_engine || "tts"} • ${d.last_tts_ms} ms`
      : "--";
    if (Array.isArray(d.log_lines)) {
      const box = qs("vdiag-log-box");
      box.textContent = d.log_lines.length ? d.log_lines.join("\n") : "Waiting for voice events...";
      box.scrollTop = box.scrollHeight;
    }
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function audioEl() {
    return qs("aide-audio");
  }

  function playQueueIndex(idx) {
    if (!musicQueue.length) return;
    if (idx < 0) idx = musicQueue.length - 1;
    if (idx >= musicQueue.length) idx = 0;
    musicQueueIdx = idx;
    const track = musicQueue[musicQueueIdx];
    const audio = audioEl();
    audio.src = `/music/track/${track.id}`;
    audio.play().catch(() => { });
    qs("np-title").textContent = track.title;
    qs("np-sub").textContent = `Mood: ${track.mood} • ${track.filename}`;
    qs("np-play-btn").textContent = "Pause";
    if (api() && api().report_music_state) {
      api().report_music_state(track.title, track.mood, true);
    }
  }

  function stepMusic(dir) {
    if (!musicQueue.length) return;
    if (musicShuffle && musicQueue.length > 1) {
      const next = Math.floor(Math.random() * musicQueue.length);
      playQueueIndex(next === musicQueueIdx ? (next + 1) % musicQueue.length : next);
      return;
    }
    playQueueIndex(musicQueueIdx + dir);
  }

  function handleMusicCommand(cmd) {
    const audio = audioEl();
    if (cmd.command === "play_queue" && Array.isArray(cmd.tracks) && cmd.tracks.length) {
      musicQueue = cmd.tracks;
      if (cmd.mood) currentMoodFilter = cmd.mood;
      playQueueIndex(0);
      if (currentView === "music") loadMusic(false);
    } else if (cmd.command === "pause") {
      audio.pause();
      qs("np-play-btn").textContent = "Play";
    } else if (cmd.command === "resume") {
      audio.play().catch(() => { });
      qs("np-play-btn").textContent = "Pause";
    } else if (cmd.command === "stop") {
      audio.pause();
      audio.currentTime = 0;
      qs("np-play-btn").textContent = "Play";
    } else if (cmd.command === "next") {
      stepMusic(1);
    } else if (cmd.command === "prev") {
      stepMusic(-1);
    } else if (cmd.command === "forward") {
      const dur = Number.isFinite(audio.duration) ? audio.duration : (audio.currentTime + 30);
      audio.currentTime = Math.min(dur, (audio.currentTime || 0) + 15);
    } else if (cmd.command === "rewind") {
      audio.currentTime = Math.max(0, (audio.currentTime || 0) - 15);
    } else if (cmd.command === "shuffle") {
      if (musicTracks.length && !musicQueue.length) musicQueue = [...musicTracks];
      musicShuffle = true;
      qs("np-shuffle-btn").classList.toggle("active", musicShuffle);
      if (musicQueue.length > 1) {
        const shuffled = [...musicQueue];
        for (let i = shuffled.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
        }
        musicQueue = shuffled;
        if (audio.paused && musicQueue.length) playQueueIndex(0);
      }
    } else if (cmd.command === "volume_down") {
      userMusicVolume = Math.max(0.05, Number((userMusicVolume - 0.2).toFixed(2)));
      qs("np-vol").value = String(Math.round(userMusicVolume * 100));
    } else if (cmd.command === "volume_up") {
      userMusicVolume = Math.min(1.0, Number((userMusicVolume + 0.2).toFixed(2)));
      qs("np-vol").value = String(Math.round(userMusicVolume * 100));
    } else if (cmd.command === "volume_set") {
      const pct = Math.max(0, Math.min(100, Number(cmd.mood) || 0));
      userMusicVolume = pct / 100;
      qs("np-vol").value = String(Math.round(pct));
    }
  }

  async function loadMusic(rescan = false) {
    if (!api()) return;
    const res = await api().list_music(null, Boolean(rescan));
    qs("music-root-label").textContent = res.library_root || "config.yaml";
    musicTracks = res.tracks || [];
    const moods = res.moods || [];

    const pills = qs("music-mood-pills");
    pills.innerHTML = "";
    ["all", ...moods].forEach((m) => {
      const btn = document.createElement("button");
      btn.className = `chip filter-btn ${currentMoodFilter === m ? "active" : ""}`;
      btn.textContent = m === "all" ? "All Moods" : m;
      btn.addEventListener("click", () => {
        currentMoodFilter = m;
        renderMusicTracks();
        pills.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
      pills.appendChild(btn);
    });
    renderMusicTracks();
  }

  function renderMusicTracks() {
    const q = (qs("music-search").value || "").trim().toLowerCase();
    const filtered = musicTracks.filter((t) => {
      const moodOk = currentMoodFilter === "all" || t.mood === currentMoodFilter;
      const qOk = !q || t.title.toLowerCase().includes(q) || t.mood.toLowerCase().includes(q);
      return moodOk && qOk;
    });
    qs("music-count-chip").textContent = `${filtered.length} tracks`;
    const list = qs("music-track-list");
    list.innerHTML = "";
    if (!filtered.length) {
      list.innerHTML = `<div class="transcript-empty">No owned audio files found here. Add .mp3, .wav, .flac, .ogg, or .m4a files inside your Music folder or mood sub-folders (e.g. happy, chill, focus).</div>`;
      return;
    }
    filtered.forEach((tr, idx) => {
      const row = document.createElement("div");
      row.className = "list-row";
      const main = document.createElement("div");
      main.className = "list-row-main";
      const title = document.createElement("div");
      title.className = "list-row-title";
      title.textContent = tr.title;
      const sub = document.createElement("div");
      sub.className = "list-row-sub";
      sub.textContent = `Mood: ${tr.mood} • ${tr.ext.toUpperCase()} • ${formatBytes(tr.size_bytes)}`;
      main.appendChild(title);
      main.appendChild(sub);

      const actions = document.createElement("div");
      actions.className = "list-row-actions";
      const playBtn = document.createElement("button");
      playBtn.className = "btn-secondary";
      playBtn.textContent = "Play";
      playBtn.addEventListener("click", () => {
        musicQueue = filtered;
        playQueueIndex(idx);
      });
      actions.appendChild(playBtn);

      row.appendChild(main);
      row.appendChild(actions);
      list.appendChild(row);
    });
  }

  function syncMapState(settings) {
    const offline = settings ? Boolean(settings.offline_mode) : true;
    const tilesOn = settings ? Boolean(settings.map_tiles_enabled) : false;
    const allowed = currentView === "map" && !offline && tilesOn;

    const overlay = qs("map-disabled-overlay");
    const chip = qs("map-status-chip");
    const reasonEl = qs("map-disabled-reason");

    if (!allowed) {
      overlay.classList.remove("hidden");
      chip.textContent = "Offline map disabled";
      reasonEl.textContent = offline
        ? "Offline Mode kill switch is ON in Security/Settings. Turn it off (and enable OSM tiles) to view OpenStreetMap tiles."
        : "OpenStreetMap tiles are turned OFF. Toggle 'Enable OSM Tiles' above or in Settings to load map tiles.";
      if (leafletMap && osmLayer) {
        leafletMap.removeLayer(osmLayer);
        osmLayer = null;
      }
      return;
    }

    overlay.classList.add("hidden");
    chip.textContent = "OSM Tiles Active";
    if (!window.L) return;

    if (!leafletMap) {
      leafletMap = window.L.map("aide-map-canvas", {
        center: [20.5937, 78.9629],
        zoom: 5,
        zoomControl: true,
      });
    }
    if (!osmLayer) {
      osmLayer = window.L.tileLayer("/tiles/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: "&copy; OpenStreetMap contributors",
      });
      osmLayer.addTo(leafletMap);
    }
    setTimeout(() => {
      if (leafletMap) leafletMap.invalidateSize();
    }, 80);
  }

  function formatCountdown(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const hrs = Math.floor(s / 3600);
    const mins = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(rem)}` : `${pad(mins)}:${pad(rem)}`;
  }

  async function loadCalendar() {
    if (!api()) return;
    const res = await api().list_calendar_events();
    const events = res.events || [];
    qs("cal-count-chip").textContent = `${events.length} events`;
    const list = qs("cal-list");
    list.innerHTML = "";
    if (!events.length) {
      list.innerHTML = `<div class="transcript-empty">No events yet. Add one on the left or import an .ics file.</div>`;
      return;
    }
    events.forEach((ev) => {
      const row = document.createElement("div");
      row.className = "list-row";
      const main = document.createElement("div");
      main.className = "list-row-main";
      const title = document.createElement("div");
      title.className = "list-row-title";
      title.textContent = ev.title;
      const sub = document.createElement("div");
      sub.className = "list-row-sub";
      sub.textContent = `${(ev.start_iso || "").replace("T", " ")} -> ${(ev.end_iso || "").replace("T", " ")}` +
        (ev.location ? ` • ${ev.location}` : "");
      main.appendChild(title);
      main.appendChild(sub);

      const actions = document.createElement("div");
      actions.className = "list-row-actions";
      const delBtn = document.createElement("button");
      delBtn.className = "btn-danger";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        await api().delete_calendar_event(ev.id);
        loadCalendar();
      });
      actions.appendChild(delBtn);

      row.appendChild(main);
      row.appendChild(actions);
      list.appendChild(row);
    });
  }

  async function addCalendarEvent() {
    if (!api()) return;
    const title = qs("cal-title").value.trim();
    const start = qs("cal-start").value;
    const end = qs("cal-end").value;
    const loc = qs("cal-location").value.trim();
    const notes = qs("cal-notes").value.trim();
    const msgEl = qs("cal-msg");
    if (!title || !start) {
      msgEl.textContent = "Please provide a title and start time.";
      return;
    }
    const res = await api().add_calendar_event(title, start, end, loc, notes);
    if (!res.ok) {
      msgEl.textContent = res.error || "Could not add event.";
      return;
    }
    qs("cal-title").value = "";
    qs("cal-location").value = "";
    qs("cal-notes").value = "";
    msgEl.textContent = "Event saved locally.";
    loadCalendar();
  }

  async function loadAlarmsTimers() {
    if (!api()) return;
    const res = await api().list_alarms_timers();
    const alarms = res.alarms || [];
    const timers = res.timers || [];
    qs("alarm-count-chip").textContent = String(alarms.length);
    qs("timer-count-chip").textContent = `${timers.length} active`;

    const aList = qs("alarm-list");
    aList.innerHTML = "";
    if (!alarms.length) {
      aList.innerHTML = `<div class="transcript-empty">No alarms set.</div>`;
    } else {
      alarms.forEach((a) => {
        const row = document.createElement("div");
        row.className = "list-row";
        const main = document.createElement("div");
        main.className = "list-row-main";
        const title = document.createElement("div");
        title.className = "list-row-title";
        title.textContent = `${a.time_hm} — ${a.label}`;
        const sub = document.createElement("div");
        sub.className = "list-row-sub";
        sub.textContent = a.one_shot ? "One-shot" : "Daily repeat";
        main.appendChild(title);
        main.appendChild(sub);

        const actions = document.createElement("div");
        actions.className = "list-row-actions";
        const sw = document.createElement("label");
        sw.className = "switch";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = Boolean(a.enabled);
        cb.addEventListener("change", async () => {
          await api().toggle_alarm(a.id, cb.checked);
          loadAlarmsTimers();
        });
        const sl = document.createElement("span");
        sl.className = "slider";
        sw.appendChild(cb);
        sw.appendChild(sl);

        const delBtn = document.createElement("button");
        delBtn.className = "btn-danger";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          await api().delete_alarm(a.id);
          loadAlarmsTimers();
        });

        actions.appendChild(sw);
        actions.appendChild(delBtn);
        row.appendChild(main);
        row.appendChild(actions);
        aList.appendChild(row);
      });
    }

    const tList = qs("timer-list");
    tList.innerHTML = "";
    if (!timers.length) {
      tList.innerHTML = `<div class="transcript-empty">No active timers.</div>`;
    } else {
      timers.forEach((t) => {
        const row = document.createElement("div");
        row.className = "list-row";
        const main = document.createElement("div");
        main.className = "list-row-main";
        const title = document.createElement("div");
        title.className = "list-row-title";
        title.textContent = `${formatCountdown(t.remaining_sec)} — ${t.label}`;
        const sub = document.createElement("div");
        sub.className = "list-row-sub";
        sub.textContent = `Duration: ${t.duration_sec}s`;
        main.appendChild(title);
        main.appendChild(sub);

        const actions = document.createElement("div");
        actions.className = "list-row-actions";
        const cancelBtn = document.createElement("button");
        cancelBtn.className = "btn-danger";
        cancelBtn.textContent = "Cancel";
        cancelBtn.addEventListener("click", async () => {
          await api().cancel_timer(t.id);
          loadAlarmsTimers();
        });
        actions.appendChild(cancelBtn);
        row.appendChild(main);
        row.appendChild(actions);
        tList.appendChild(row);
      });
    }
  }

  async function toggleSetting(key, value) {
    if (!api()) return;
    const res = await api().set_setting(key, Boolean(value));
    applyLiveState(res);
    if (currentView === "security") loadAudit();
  }

  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    qs("send-btn").addEventListener("click", sendCommand);
    qs("cmd-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendCommand();
    });
    qs("ptt-btn").addEventListener("click", () => {
      if (api()) api().push_to_talk();
    });
    if (qs("live-mode-btn")) {
      qs("live-mode-btn").addEventListener("click", async () => {
        if (!api() || !api().toggle_live_mode) return;
        const res = await api().toggle_live_mode();
        applyLiveState(res);
      });
    }
    if (qs("mute-mic-btn")) {
      qs("mute-mic-btn").addEventListener("click", async () => {
        if (!api() || !api().toggle_force_mute) return;
        const res = await api().toggle_force_mute();
        applyLiveState(res);
      });
    }
    if (qs("home-results-save-btn")) {
      qs("home-results-save-btn").addEventListener("click", async () => {
        if (!api() || !api().save_cloud_result) return;
        const btn = qs("home-results-save-btn");
        const orig = btn.textContent;
        btn.disabled = true;
        btn.textContent = "Saving...";
        try {
          const res = await api().save_cloud_result("", "", ".txt");
          applyLiveState(res);
          btn.textContent = res && res.ok ? "Saved!" : "Failed";
          if (res && res.ok && qs("results-meta-chip") && res.filename) {
            qs("results-meta-chip").textContent = `Saved: ${res.filename}`;
          }
        } catch (_) {
          btn.textContent = "Failed";
        }
        setTimeout(() => {
          btn.textContent = orig;
          btn.disabled = false;
        }, 1800);
      });
    }
    if (qs("home-results-clear-btn")) {
      qs("home-results-clear-btn").addEventListener("click", () => {
        if (qs("home-results-card")) qs("home-results-card").classList.add("hidden");
      });
    }

    qs("app-search").addEventListener("input", () => renderApps(allApps));
    qs("refresh-apps-btn").addEventListener("click", () => loadApps(true));
    qs("files-roots-btn").addEventListener("click", () => loadFolder(null));

    document.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentAuditCategory = btn.dataset.cat;
        document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        loadAudit();
      });
    });

    qs("sec-offline-toggle").addEventListener("change", (e) => toggleSetting("offline_mode", e.target.checked));
    qs("set-offline-toggle").addEventListener("change", (e) => toggleSetting("offline_mode", e.target.checked));
    qs("set-wake-toggle").addEventListener("change", (e) => toggleSetting("wake_word_enabled", e.target.checked));
    qs("set-tts-toggle").addEventListener("change", (e) => toggleSetting("tts_enabled", e.target.checked));
    qs("set-speak-typed-toggle").addEventListener("change", (e) => toggleSetting("speak_typed_replies", e.target.checked));
    qs("set-llm-toggle").addEventListener("change", (e) => toggleSetting("llm_enabled", e.target.checked));
    if (qs("set-cloud-toggle")) {
      qs("set-cloud-toggle").addEventListener("change", async (e) => {
        const on = Boolean(e.target.checked);
        if (!api()) return;
        if (on) await api().set_setting("offline_mode", false);
        const res = await api().set_setting("cloud_enabled", on);
        applyLiveState(res);
        if (currentView === "security") loadAudit();
      });
    }
    if (qs("set-cloud-results-toggle")) {
      qs("set-cloud-results-toggle").addEventListener("change", (e) => toggleSetting("cloud_results_enabled", e.target.checked));
    }
    if (qs("set-cloud-live-toggle")) {
      qs("set-cloud-live-toggle").addEventListener("change", (e) => toggleSetting("cloud_live_web_enabled", e.target.checked));
    }
    if (qs("set-cloud-key-save-btn")) {
      qs("set-cloud-key-save-btn").addEventListener("click", async () => {
        if (!api()) return;
        const inp = qs("set-cloud-key-input");
        const val = (inp.value || "").trim();
        const res = await api().set_cloud_key(val);
        inp.value = "";
        if (res.ok) {
          await api().set_setting("offline_mode", false);
          const enabledRes = await api().set_setting("cloud_enabled", true);
          applyLiveState(enabledRes);
        } else if (res.settings) {
          applyLiveState({ settings: res.settings });
        }
        if (qs("cloud-key-status")) {
          const hasKey = Boolean(res.cloud_key_saved);
          qs("cloud-key-status").textContent = res.status_text || (hasKey ? "key saved: yes" : "key saved: no");
          qs("cloud-key-status").classList.toggle("chip-ok", hasKey);
          qs("cloud-key-status").classList.toggle("chip-warn", !hasKey);
        }
        if (qs("cloud-settings-msg")) {
          qs("cloud-settings-msg").textContent = res.ok
            ? "Key saved and Gemini Cloud Brain is now active."
            : (res.error || "Could not save key.");
        }
        if (currentView === "settings") loadSettingsInfo();
      });
    }
    if (qs("set-cloud-key-clear-btn")) {
      qs("set-cloud-key-clear-btn").addEventListener("click", async () => {
        if (!api() || !api().clear_cloud_key) return;
        const res = await api().clear_cloud_key();
        if (qs("cloud-key-status")) {
          qs("cloud-key-status").textContent = res.status_text || "key saved: no";
          qs("cloud-key-status").classList.remove("chip-ok");
          qs("cloud-key-status").classList.add("chip-warn");
        }
        if (qs("cloud-settings-msg")) {
          qs("cloud-settings-msg").textContent = "Stored API key removed.";
        }
        if (res.settings) applyLiveState({ settings: res.settings });
        if (currentView === "settings") loadSettingsInfo();
      });
    }
    if (qs("set-cloud-humor-select")) {
      qs("set-cloud-humor-select").addEventListener("change", async (e) => {
        if (!api()) return;
        const res = await api().set_setting("cloud_humor", e.target.value);
        applyLiveState(res);
        if (qs("cloud-settings-msg")) {
          qs("cloud-settings-msg").textContent = `Humor set to ${e.target.value}.`;
        }
      });
    }

    // Part F1: Voice Diagnostics controls
    qs("voice-refresh-btn").addEventListener("click", () => loadVoiceDiagnostics(true));
    qs("voice-ptt-test-btn").addEventListener("click", () => {
      if (api()) api().push_to_talk();
    });
    qs("vdiag-reset-peak").addEventListener("click", async () => {
      if (api()) {
        await api().reset_voice_peak();
        loadVoiceDiagnostics(false);
      }
    });
    qs("vdiag-device-select").addEventListener("change", async (e) => {
      if (api()) {
        await api().set_setting("input_device", parseInt(e.target.value, 10));
        loadVoiceDiagnostics(false);
      }
    });
    qs("vdiag-tts-select").addEventListener("change", async (e) => {
      if (api()) await api().set_setting("tts_voice", e.target.value);
    });
    qs("vdiag-stt-select").addEventListener("change", async (e) => {
      if (api()) await api().set_setting("stt_model", e.target.value);
    });
    qs("vdiag-sens-slider").addEventListener("input", (e) => {
      qs("vdiag-sens-label").textContent = Number(e.target.value).toFixed(2);
    });
    qs("vdiag-sens-slider").addEventListener("change", async (e) => {
      if (api()) await api().set_setting("wake_sensitivity", parseFloat(e.target.value));
    });
    qs("vdiag-thresh-slider").addEventListener("input", (e) => {
      qs("vdiag-thresh-label").textContent = Number(e.target.value).toFixed(3);
    });
    qs("vdiag-thresh-slider").addEventListener("change", async (e) => {
      if (api()) await api().set_setting("speech_threshold", parseFloat(e.target.value));
    });
    qs("vdiag-tts-btn").addEventListener("click", async () => {
      if (!api()) return;
      qs("vdiag-tts-status").textContent = "Speaking...";
      const res = await api().test_voice_tts(qs("vdiag-tts-input").value);
      qs("vdiag-tts-status").textContent = res.ok
        ? `OK via ${res.engine} (${res.first_word_ms} ms to first word)`
        : `Error: ${res.error || "failed"}`;
      loadVoiceDiagnostics(false);
    });
    qs("set-map-tiles-toggle").addEventListener("change", (e) => toggleSetting("map_tiles_enabled", e.target.checked));
    qs("map-tiles-toggle").addEventListener("change", (e) => toggleSetting("map_tiles_enabled", e.target.checked));
    qs("home-map-open-btn").addEventListener("click", () => switchView("map"));

    // Phase E: Local Music Player controls
    const audio = audioEl();
    audio.volume = userMusicVolume;
    audio.addEventListener("ended", () => stepMusic(1));
    audio.addEventListener("timeupdate", () => {
      qs("np-cur-time").textContent = formatDuration(audio.currentTime);
      qs("np-dur-time").textContent = formatDuration(audio.duration || 0);
      if (audio.duration > 0) {
        qs("np-seek").value = String(Math.round((audio.currentTime / audio.duration) * 100));
      }
    });
    qs("np-seek").addEventListener("input", (e) => {
      if (audio.duration > 0) {
        audio.currentTime = (Number(e.target.value) / 100) * audio.duration;
      }
    });
    qs("np-vol").addEventListener("input", (e) => {
      userMusicVolume = Math.max(0, Math.min(1, Number(e.target.value) / 100));
      audio.volume = userMusicVolume;
    });
    qs("np-play-btn").addEventListener("click", () => {
      if (!audio.src && musicTracks.length) {
        musicQueue = musicTracks;
        playQueueIndex(0);
        return;
      }
      if (audio.paused) {
        audio.play().catch(() => { });
        qs("np-play-btn").textContent = "Pause";
      } else {
        audio.pause();
        qs("np-play-btn").textContent = "Play";
      }
    });
    qs("np-prev-btn").addEventListener("click", () => stepMusic(-1));
    qs("np-next-btn").addEventListener("click", () => stepMusic(1));
    qs("np-shuffle-btn").addEventListener("click", () => {
      musicShuffle = !musicShuffle;
      qs("np-shuffle-btn").classList.toggle("active", musicShuffle);
    });
    qs("music-rescan-btn").addEventListener("click", () => loadMusic(true));
    qs("music-search").addEventListener("input", renderMusicTracks);

    // Phase B: Calendar, Alarms, Timers, Alert Banner & Confirmation Modal
    qs("dismiss-alert-btn").addEventListener("click", async () => {
      if (api()) applyLiveState(await api().dismiss_alert());
    });
    qs("confirm-cancel-btn").addEventListener("click", async () => {
      if (api() && activeConfirmId) applyLiveState(await api().resolve_confirmation(activeConfirmId, false));
    });
    qs("confirm-approve-btn").addEventListener("click", async () => {
      if (api() && activeConfirmId) applyLiveState(await api().resolve_confirmation(activeConfirmId, true));
    });

    qs("cal-add-btn").addEventListener("click", addCalendarEvent);
    qs("cal-import-btn").addEventListener("click", async () => {
      if (!api()) return;
      const res = await api().import_ics_dialog();
      if (res.ok) {
        qs("cal-msg").textContent = `Imported ${res.imported} event(s).`;
        loadCalendar();
      } else if (!res.cancelled) {
        qs("cal-msg").textContent = res.error || "Import failed.";
      }
    });
    qs("cal-export-btn").addEventListener("click", async () => {
      if (!api()) return;
      const res = await api().request_export_ics_dialog();
      if (res.ok) {
        applyLiveState(res);
      } else if (!res.cancelled) {
        qs("cal-msg").textContent = res.error || "Export blocked.";
      }
    });
    qs("cal-gcal-btn").addEventListener("click", async () => {
      if (!api()) return;
      const res = await api().request_open_google_calendar();
      if (res.ok) applyLiveState(res);
      else qs("cal-msg").textContent = res.error || "Blocked.";
    });

    qs("alarm-add-btn").addEventListener("click", async () => {
      if (!api()) return;
      const t = qs("alarm-time").value;
      const lbl = qs("alarm-label").value.trim() || "Alarm";
      const oneShot = !qs("alarm-repeat").checked;
      const res = await api().add_alarm(t, lbl, oneShot);
      if (!res.ok) {
        qs("alarm-msg").textContent = res.error || "Could not add alarm.";
      } else {
        qs("alarm-msg").textContent = `Alarm set for ${t}.`;
        qs("alarm-label").value = "";
        loadAlarmsTimers();
      }
    });

    qs("timer-add-btn").addEventListener("click", async () => {
      if (!api()) return;
      const mins = Number(qs("timer-mins").value) || 0;
      const secs = Number(qs("timer-secs").value) || 0;
      const total = mins * 60 + secs;
      const lbl = qs("timer-label").value.trim() || "Timer";
      const res = await api().add_timer(total, lbl);
      if (!res.ok) {
        qs("timer-msg").textContent = res.error || "Invalid duration.";
      } else {
        qs("timer-msg").textContent = `Timer '${lbl}' started.`;
        qs("timer-label").value = "";
        loadAlarmsTimers();
      }
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!api()) return;
        const sec = Number(btn.dataset.sec) || 60;
        await api().add_timer(sec, `${Math.round(sec / 60)}m Timer`);
        loadAlarmsTimers();
      });
    });

    // Set default datetime-local for new calendar events to next hour
    const now = new Date();
    now.setMinutes(0, 0, 0);
    now.setHours(now.getHours() + 1);
    const pad = (n) => String(n).padStart(2, "0");
    qs("cal-start").value = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}T${pad(now.getHours())}:00`;

    document.addEventListener("visibilitychange", () => {
      if (api() && api().set_map_view_active) {
        api().set_map_view_active(!document.hidden && currentView === "map");
      }
      if (!document.hidden) pollOnce();
    });
  }

  async function init() {
    brainCanvas = new window.AideNeuralBrain(qs("neural-canvas"));
    bindEvents();
    const snap = await api().get_snapshot();
    applyLiveState(snap);
    pollTimer = setInterval(pollOnce, 120);
  }

  if (window.pywebview) {
    init();
  } else {
    window.addEventListener("pywebviewready", init);
  }
})();

