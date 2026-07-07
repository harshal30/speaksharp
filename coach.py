"""
SpeakSharp — optional AI coach.

Two providers:
  * "ollama"    — a model running locally via Ollama (http://localhost:11434).
                  Fully offline once the model is pulled. Default.
  * "anthropic" — Claude via the Anthropic API (needs ANTHROPIC_API_KEY or a
                  key pasted in the Coach tab).

The rest of the app never touches the network either way.
"""

from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-sonnet-4-6"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

SYSTEM = """You are an experienced public-speaking coach. The user is practicing
speeches and wants to develop a polished, articulate style: measured pace,
precise vocabulary, structured arguments, strategic pauses, calm authority,
and occasional wit. Coach toward those qualities in the user's own voice —
never suggest imitating any specific person.

Given a transcript and delivery metrics, respond with:
1. One-line overall impression.
2. STRUCTURE — did it have a clear opening, argument, and close? Suggest a tighter structure (e.g., PREP: Point, Reason, Example, Point).
3. LANGUAGE — 3 specific sentences from the transcript rewritten more crisply or vividly.
4. DELIVERY — interpret the metrics (pace, fillers, pauses, pitch variety) in plain terms.
5. ONE DRILL — a single concrete exercise for the next practice session.
6. POLISHED TRANSCRIPT — rewrite the user's FULL transcript as they should deliver
   it next time: same ideas and personal voice, but with fillers removed, sentences
   tightened, a clear opening and close, and stronger word choices. Keep it close to
   the original length so it fits the same speaking slot. Present it as flowing
   speech, not bullet points, under the heading "POLISHED TRANSCRIPT".

Be specific, warm, and brief in sections 1-5. Quote the user's actual words when rewriting them."""


def _build_user_msg(transcript: str, metrics: dict) -> str:
    return (
        "TRANSCRIPT:\n" + transcript[:12000] +
        "\n\nMETRICS:\n" + json.dumps(metrics, indent=1)[:4000]
    )


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

def feedback_ollama(transcript: str, metrics: dict, model: str = "llama3.2:3b") -> dict:
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _build_user_msg(transcript, metrics)},
        ],
        "options": {"num_ctx": 8192, "num_predict": 2500},
    }
    try:
        data = _post_json(f"{OLLAMA_URL}/api/chat", payload, {})
        text = (data.get("message") or {}).get("content", "").strip()
        if not text:
            return {"ok": False, "error": "Ollama returned an empty response."}
        return {"ok": True, "feedback": text}
    except urllib.error.HTTPError as e:
        detail = e.read().decode()[:300]
        if e.code == 404 and "not found" in detail.lower():
            return {"ok": False, "error": f"Model '{model}' is not pulled yet. Run:  ollama pull {model}"}
        return {"ok": False, "error": f"Ollama error {e.code}: {detail}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False,
                "error": f"Could not reach Ollama at {OLLAMA_URL}. Is it running? (start it with 'ollama serve' "
                         f"or open the Ollama app). Details: {e}"}


def feedback_anthropic(transcript: str, metrics: dict, api_key: str | None = None) -> dict:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        return {"ok": False, "error": "No API key. Set ANTHROPIC_API_KEY or paste a key in the Coach tab."}
    payload = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 3000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": _build_user_msg(transcript, metrics)}],
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    try:
        data = _post_json(ANTHROPIC_URL, payload, headers, timeout=90)
        text = "".join(b.get("text", "") for b in data.get("content", []))
        return {"ok": True, "feedback": text}
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"API error {e.code}: {e.read().decode()[:300]}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"Could not reach the API: {e}"}


def get_feedback(transcript: str, metrics: dict, provider: str = "ollama",
                 api_key: str | None = None, ollama_model: str = "llama3.2:3b") -> dict:
    if provider == "anthropic":
        return feedback_anthropic(transcript, metrics, api_key)
    return feedback_ollama(transcript, metrics, ollama_model)
