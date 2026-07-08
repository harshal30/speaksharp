# SpeakSharp 🎙️

**A private, offline public-speaking practice studio.** Record a speech, get it transcribed and scored on your own machine, and watch your delivery improve session by session — no cloud, no subscription, no audio ever leaving your computer.


![Practice tab — recording studio and impromptu drills](docs/Practice_Tab.png)

![AI Coach tab — local LLM feedback](docs/AI_Coach_Tab.png)

## Why

Most speaking-practice tools upload your voice to someone's server. SpeakSharp runs entirely locally: speech recognition via [faster-whisper](https://github.com/SYSTRAN/faster-whisper), delivery analytics in NumPy, and an optional AI coach powered by a local LLM through [Ollama](https://ollama.com). Your rambling first takes stay between you and your laptop.

## What it measures

Every session gets a 0–100 delivery score built from five sub-scores:

| Dimension | What's analyzed |
|---|---|
| **Pace** | Words per minute, plus a pace-over-time chart against the 120–160 wpm sweet spot |
| **Fluency** | Filler words ("um", "uh", "like", "you know"…), counted and highlighted in your transcript |
| **Pauses** | Strategic pauses vs. awkward dead air (word-level timestamps) |
| **Vocal variety** | Pitch and loudness variation — monotone detection via autocorrelation pitch tracking |
| **Vocabulary** | Lexical richness (moving-window TTR) and over-used words |

Plus: an **impromptu topic generator** (current affairs, science, workplace, abstract) with a 30-second prep timer for classic PREP drills, and a **progress tab** that tracks your score trend across sessions.

## AI Coach (optional)

After the numbers, get qualitative feedback: structure critique, three of your sentences rewritten more crisply, interpretation of your metrics, one drill for next time — and a fully **polished rewrite of your transcript** to deliver on your next take.

Two providers, switchable in the UI:

- **Local via Ollama** (default, fully offline) — works well with small models; `llama3.2:3b` runs fine on a 16 GB laptop with no GPU.
- **Anthropic API** — higher-quality feedback using your own API key. Only the text transcript and metrics are sent, never audio.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/YOUR_USERNAME/speaksharp.git
cd speaksharp
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The app opens at `http://127.0.0.1:8765`. The first analysis downloads the speech-recognition model (~150 MB, one time); everything after that is offline.

For the local AI coach:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
```

### Windows note

Windows 11 machines with **Smart App Control** enabled will block the unsigned native libraries that Python's speech stack depends on (`DLL load failed... Application Control policy`). The reliable workaround is running SpeakSharp inside **WSL2** — the browser on Windows handles the microphone, the server runs in Linux, and everything meets at `localhost`:

```bash
wsl --install                    # in admin PowerShell, then reboot
# inside Ubuntu:
sudo apt update && sudo apt install -y python3-venv python3-pip
git clone https://github.com/YOUR_USERNAME/speaksharp.git
cd speaksharp && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && python app.py
```

On 16 GB machines, consider capping WSL at `memory=10GB` in `C:\Users\<you>\.wslconfig` so the LLM and transcription model have headroom.

## How it works

```
Browser (MediaRecorder) ──▶ Flask ──▶ faster-whisper (word timestamps)
                                   ├─▶ metrics: pace / fillers / pauses (NumPy)
                                   ├─▶ pitch & loudness (autocorrelation F0)
                                   ├─▶ scoring + tips
                                   └─▶ optional coach: Ollama or Anthropic API
```

- `app.py` — Flask server, routes, session history
- `analyzer.py` — audio decoding, transcription, all metrics and scoring
- `coach.py` — LLM feedback providers
- `templates/index.html` — the entire UI (no build step, no frameworks)

Session history is stored in a local `history.json` (gitignored).

## A practice routine that works

1. Draw an impromptu topic → 30 s prep → speak 2 minutes using PREP (Point, Reason, Example, Point).
2. Read your results. Fix the **one** biggest tip, not everything at once.
3. Re-record the same topic immediately and compare scores.
4. When you get the polished transcript from the coach, deliver *that* as your next take — it isolates wording improvements from delivery improvements.

## Troubleshooting

| Problem | Fix |
|---|---|
| Mic not recording | Allow microphone in the browser (padlock icon) and in OS privacy settings |
| First analysis very slow | One-time model download; later runs take ~10–30 s for a 2-min clip |
| Transcript misses words | Switch accuracy to **Small** in the Practice tab |
| Coach times out | Check `ollama list` shows your model; try a smaller one (`llama3.2:3b`) |
| Port in use | Change `PORT` at the top of `app.py` |

## License

MIT — see [LICENSE](LICENSE).
