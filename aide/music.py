"""Opens Spotify search results. Auto-play needs the Spotify API (next stage)."""
import os, sys, subprocess, urllib.parse, webbrowser

def play(cfg, query):
    q = urllib.parse.quote(query)
    try:
        if os.name == "nt":
            os.startfile(f"spotify:search:{q}")
        elif sys.platform == "darwin":
            subprocess.Popen(["open", f"spotify:search:{q}"])
        else:
            raise OSError
    except OSError:
        webbrowser.open(f"https://open.spotify.com/search/{q}")
    return f"Opening Spotify for {query}."

def mood(cfg, name):
    q = cfg["moods"].get(name)
    return play(cfg, q) if q else f"I don't know the mood {name}. Known moods: " + ", ".join(cfg["moods"]) + "."
