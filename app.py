"""
SpeakSharp — local web app for public-speaking practice.

Run:  python app.py     (then it opens http://127.0.0.1:8765 in your browser)
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request

import analyzer
import coach

APP_DIR = Path(__file__).resolve().parent
HISTORY_FILE = APP_DIR / "history.json"
PORT = 8765

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024  # 300 MB uploads

# ---------------------------------------------------------------------------
# Practice topics (impromptu bank)
# ---------------------------------------------------------------------------

TOPICS = {
    "Current affairs & policy": [
        "Should India prioritise strategic autonomy over formal alliances?",
        "Is a multipolar world safer than a bipolar one?",
        "Should English remain a working language of Indian public life?",
        "Can diplomacy and plain speaking coexist?",
        "Is soft power more durable than hard power?",
        "Should voting be made compulsory?",
        "Does social media strengthen or weaken democracy?",
    ],
    "Science & technology": [
        "Will AI create more jobs than it destroys?",
        "Should scientific research be judged by its applications?",
        "Is space exploration worth the cost for a developing nation?",
        "Should students be allowed to use AI in exams?",
        "Explain your own research to a smart 15-year-old.",
    ],
    "Workplace & career": [
        "Convince a sceptical committee to fund your project.",
        "Deliver bad news to your team without losing morale.",
        "Introduce yourself in 60 seconds at a conference.",
        "Defend a decision you made that turned out to be wrong.",
        "Pitch your thesis in exactly two minutes.",
    ],
    "Abstract & fun": [
        "Is failure a better teacher than success?",
        "If you could add one subject to every school, what and why?",
        "Argue that boredom is useful.",
        "The best advice you ever ignored.",
        "Defend an unpopular opinion you genuinely hold.",
    ],
}


def load_history() -> list[dict]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def save_history(items: list[dict]) -> None:
    HISTORY_FILE.write_text(json.dumps(items, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/topics")
def topics():
    category = request.args.get("category", "")
    if category in TOPICS:
        pool = TOPICS[category]
    else:
        pool = [t for v in TOPICS.values() for t in v]
    return jsonify({"topic": random.choice(pool), "categories": list(TOPICS)})


@app.post("/api/analyze")
def analyze_route():
    file = request.files.get("audio")
    if not file:
        return jsonify({"ok": False, "error": "No audio received."}), 400

    model_size = request.form.get("model", "base")
    label = request.form.get("label", "").strip() or "Practice session"

    suffix = Path(file.filename or "clip.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name
    try:
        result = analyzer.analyze_file(tmp_path, model_size=model_size)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Analysis failed: {e}"}), 500
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    if result.get("ok"):
        history = load_history()
        history.append({
            "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "label": label,
            "duration": result["duration"],
            "wpm": result["pace"]["wpm"],
            "fillers_per_min": round(result["fillers"]["weighted_total"] / max(result["spoken_minutes"], 0.1), 1),
            "overall": result["scores"]["overall"],
            "subscores": result["scores"]["subscores"],
        })
        save_history(history[-200:])

    return jsonify(result)


@app.get("/api/history")
def history_route():
    return jsonify(load_history())


@app.post("/api/history/clear")
def history_clear():
    save_history([])
    return jsonify({"ok": True})


@app.post("/api/coach")
def coach_route():
    payload = request.get_json(force=True, silent=True) or {}
    transcript = payload.get("transcript", "")
    metrics = payload.get("metrics", {})
    if not transcript:
        return jsonify({"ok": False, "error": "Run an analysis first — there is no transcript yet."})
    return jsonify(coach.get_feedback(
        transcript, metrics,
        provider=payload.get("provider", "ollama"),
        api_key=payload.get("api_key") or None,
        ollama_model=payload.get("ollama_model") or "llama3.2:3b",
    ))


@app.post("/api/warmup")
def warmup():
    """Pre-download / load the speech model so the first analysis is fast."""
    size = (request.get_json(force=True, silent=True) or {}).get("model", "base")
    try:
        analyzer.get_model(size)
        return jsonify({"ok": True})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)})


def _open_browser():
    time.sleep(1.2)
    webbrowser.open(f"http://127.0.0.1:{PORT}")


if __name__ == "__main__":
    threading.Thread(target=_open_browser, daemon=True).start()
    print(f"\n  SpeakSharp running at http://127.0.0.1:{PORT}  (Ctrl+C to stop)\n")
    app.run(host="127.0.0.1", port=PORT, debug=False)
