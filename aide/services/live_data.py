"""Opt-in read-only public live data fetcher (weather, trending charts, web reference snippets)."""

from __future__ import annotations

import contextlib
import json
import re
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterator

_WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}

_WEATHER_RE = re.compile(
    r"\b(?:weather|temperature|temp|forecast|humid(?:ity)?|rain(?:ing)?|climate)\b", re.I
)
_TRENDING_MUSIC_RE = re.compile(
    r"\b(?:trending|top|chart(?:s|ing)?|popular|hit|most\s+played|hot)\b.*\b(?:song|songs|music|track|tracks|singer|artist)\b"
    r"|\b(?:song|songs|music|track|tracks)\b.*\b(?:trending|top|chart(?:s|ing)?|popular|right\s+now)\b"
    r"|\b(?:current|worldwide|top|right\s+now)\b.*\bpending\s+songs?\b",
    re.I,
)
_WEB_LOOKUP_RE = re.compile(
    r"\b(?:check\s+(?:the\s+)?(?:net|internet|web)|search\s+(?:the\s+)?(?:net|web|online)|"
    r"look\s+up|today(?:'s)?\s+news|latest\s+(?:news|version|release|price|score|update)|"
    r"who\s+won|price\s+of|stock\s+price|exchange\s+rate|score\s+of|ceo\s+of|prime\s+minister\s+of|"
    r"president\s+of|python\s+releases?)\b",
    re.I,
)


def _fetch_json(
    url: str,
    *,
    request_scope: Callable[[str], contextlib.AbstractContextManager[Any]] | None,
    urlopen_fn: Callable[..., Any],
    timeout_sec: float = 4.0,
) -> Any:
    host = urllib.parse.urlparse(url).hostname or ""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AIDE-Assistant/1.0", "Accept": "application/json"},
    )
    ctx = request_scope(host) if request_scope is not None else contextlib.nullcontext()
    with ctx:
        with urlopen_fn(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
    return json.loads(raw)


def _extract_city(utterance: str) -> str:
    m = re.search(
        r"\b(?:at|in|for|of)\s+([A-Za-z][A-Za-z .'-]{1,40}?)(?:\s+(?:right\s+now|today|now|please)\b|[?.!]|$)",
        utterance or "",
        flags=re.I,
    )
    if m:
        city = re.sub(r"\s+", " ", m.group(1)).strip(" ,.?!")
        if city.lower() not in {"the", "my", "this", "right", "now", "today"}:
            return city
    return ""


def fetch_weather_summary(
    city: str,
    *,
    request_scope: Callable[[str], contextlib.AbstractContextManager[Any]] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
    timeout_sec: float = 4.0,
) -> str:
    """Fetch verified real-time weather for a city via Open-Meteo (zero API key)."""
    if not city:
        return ""
    uopen = urlopen_fn or urllib.request.urlopen
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?name="
        + urllib.parse.quote(city)
        + "&count=1&format=json"
    )
    geo = _fetch_json(geo_url, request_scope=request_scope, urlopen_fn=uopen, timeout_sec=timeout_sec)
    results = (geo or {}).get("results") or []
    if not results:
        return ""
    loc = results[0]
    lat = loc["latitude"]
    lon = loc["longitude"]
    label = ", ".join(p for p in (loc.get("name"), loc.get("admin1"), loc.get("country_code")) if p)
    wx_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code"
        "&daily=temperature_2m_max,temperature_2m_min&timezone=auto&forecast_days=1"
    )
    wx = _fetch_json(wx_url, request_scope=request_scope, urlopen_fn=uopen, timeout_sec=timeout_sec)
    cur = (wx or {}).get("current") or {}
    daily = (wx or {}).get("daily") or {}
    temp = cur.get("temperature_2m")
    feels = cur.get("apparent_temperature")
    hum = cur.get("relative_humidity_2m")
    wind = cur.get("wind_speed_10m")
    wcode = int(cur.get("weather_code", -1)) if cur.get("weather_code") is not None else -1
    cond = _WMO_CODES.get(wcode, f"weather code {wcode}")
    hi = (daily.get("temperature_2m_max") or [None])[0]
    lo = (daily.get("temperature_2m_min") or [None])[0]
    range_str = f", today's range {lo}–{hi}°C" if lo is not None and hi is not None else ""
    return (
        f"[Live Weather Data for {label}: {temp}°C (feels like {feels}°C), {cond}, "
        f"humidity {hum}%, wind {wind} km/h{range_str}.]"
    )


def fetch_trending_songs_summary(
    region: str = "in",
    *,
    request_scope: Callable[[str], contextlib.AbstractContextManager[Any]] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
    timeout_sec: float = 4.0,
) -> str:
    """Fetch current top played songs from Apple Music public JSON charts (IN + US)."""
    uopen = urlopen_fn or urllib.request.urlopen
    lines: list[str] = []
    for code, title in ((region, "India Top Songs"), ("us", "Global/US Top Songs")):
        url = f"https://rss.marketingtools.apple.com/api/v2/{code}/music/most-played/8/songs.json"
        try:
            data = _fetch_json(url, request_scope=request_scope, urlopen_fn=uopen, timeout_sec=timeout_sec)
            items = ((data or {}).get("feed") or {}).get("results") or []
            top = [
                f"{idx + 1}. {it.get('name', '?')} — {it.get('artistName', '?')}"
                for idx, it in enumerate(items[:6])
                if isinstance(it, dict)
            ]
            if top:
                lines.append(f"{title}: " + "; ".join(top))
        except Exception:
            continue
    if not lines:
        return ""
    return "[Live Music Charts Right Now: " + " | ".join(lines) + "]"


def fetch_web_snippets(
    query: str,
    *,
    request_scope: Callable[[str], contextlib.AbstractContextManager[Any]] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
    timeout_sec: float = 4.0,
) -> str:
    """Fetch short public reference snippets via DuckDuckGo Instant Answer and Wikipedia Search."""
    uopen = urlopen_fn or urllib.request.urlopen
    clean_q = re.sub(
        r"\b(?:check\s+(?:the\s+)?(?:net|internet|web)|search\s+(?:the\s+)?(?:net|web)|tell\s+me|please|right\s+now)\b",
        " ",
        query or "",
        flags=re.I,
    )
    clean_q = re.sub(r"\s+", " ", clean_q).strip(" ?.!,'\"")
    if not clean_q:
        return ""

    snippets: list[str] = []
    try:
        ddg_url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote(clean_q) + "&format=json&no_html=1&skip_disambig=1"
        ddg = _fetch_json(ddg_url, request_scope=request_scope, urlopen_fn=uopen, timeout_sec=timeout_sec)
        ans = str((ddg or {}).get("Answer") or "").strip()
        abs_txt = str((ddg or {}).get("AbstractText") or "").strip()
        if ans:
            snippets.append(f"Instant Answer: {ans[:280]}")
        if abs_txt:
            snippets.append(f"Summary: {abs_txt[:420]}")
    except Exception:
        pass

    if not snippets:
        try:
            wiki_url = (
                "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch="
                + urllib.parse.quote(clean_q)
                + "&format=json&srlimit=3"
            )
            wiki = _fetch_json(wiki_url, request_scope=request_scope, urlopen_fn=uopen, timeout_sec=timeout_sec)
            hits = (((wiki or {}).get("query") or {}).get("search")) or []
            for h in hits[:3]:
                title = str(h.get("title") or "").strip()
                snip = re.sub(r"<[^>]+>", "", str(h.get("snippet") or "")).strip()
                if title and snip:
                    snippets.append(f"Wikipedia ({title}): {snip[:220]}")
        except Exception:
            pass

    if not snippets:
        return ""
    return "[Live Public Reference Snippets: " + " | ".join(snippets) + "]"


def fetch_live_context(
    utterance: str,
    *,
    request_scope: Callable[[str], contextlib.AbstractContextManager[Any]] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
    timeout_sec: float = 4.0,
) -> tuple[str, str]:
    """Fetch public live context when query asks for weather, trending music, or web facts.

    Returns (context_text, source_kind) without raising on transient failures.
    """
    txt = (utterance or "").strip()
    if not txt:
        return "", ""
    try:
        if _WEATHER_RE.search(txt):
            city = _extract_city(txt)
            if city:
                wx = fetch_weather_summary(
                    city,
                    request_scope=request_scope,
                    urlopen_fn=urlopen_fn,
                    timeout_sec=timeout_sec,
                )
                if wx:
                    return wx, "weather"

        if _TRENDING_MUSIC_RE.search(txt):
            charts = fetch_trending_songs_summary(
                request_scope=request_scope,
                urlopen_fn=urlopen_fn,
                timeout_sec=timeout_sec,
            )
            if charts:
                return charts, "music_charts"

        if _WEB_LOOKUP_RE.search(txt):
            web = fetch_web_snippets(
                txt,
                request_scope=request_scope,
                urlopen_fn=urlopen_fn,
                timeout_sec=timeout_sec,
            )
            if web:
                return web, "web_ref"
    except Exception:
        return "", ""
    return "", ""
