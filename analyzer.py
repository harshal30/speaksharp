"""
SpeakSharp — speech analysis engine.

Pipeline:
  1. Decode any audio/video file to 16 kHz mono PCM (via PyAV, bundled with faster-whisper).
  2. Transcribe with faster-whisper (word-level timestamps).
  3. Compute delivery metrics: pace, fillers, pauses, vocal variety, vocabulary.
  4. Produce sub-scores, an overall score, and concrete coaching tips.

Everything runs locally. The only download is the speech model on first run.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field, asdict

import numpy as np

SAMPLE_RATE = 16000

# Filler words / phrases (heuristic). Two-word phrases are checked first.
FILLER_PHRASES = [
    "you know", "i mean", "sort of", "kind of", "you see",
]
FILLER_WORDS = [
    "um", "uh", "umm", "uhh", "erm", "hmm", "like", "basically",
    "actually", "literally", "right", "okay", "so", "well",
]
# Words that are fillers only in some positions; we count them at reduced weight.
SOFT_FILLERS = {"like", "so", "right", "okay", "well", "actually", "literally"}

WORD_RE = re.compile(r"[a-zA-Z']+")


# ----------------------------------------------------------------------------
# Audio decoding
# ----------------------------------------------------------------------------

def decode_audio(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any container (webm/wav/mp3/m4a/mp4...) to mono float32 PCM."""
    import av  # bundled as a dependency of faster-whisper

    resampler = av.audio.resampler.AudioResampler(
        format="s16", layout="mono", rate=sample_rate
    )
    chunks = []
    with av.open(path, metadata_errors="ignore") as container:
        stream = next(s for s in container.streams if s.type == "audio")
        for frame in container.decode(stream):
            frame.pts = None
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    pcm = np.concatenate(chunks).astype(np.float32) / 32768.0
    return pcm


# ----------------------------------------------------------------------------
# Transcription (lazy-loaded model, kept in memory between requests)
# ----------------------------------------------------------------------------

_MODEL = None
_MODEL_SIZE = None


def get_model(size: str = "base"):
    global _MODEL, _MODEL_SIZE
    if _MODEL is None or _MODEL_SIZE != size:
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel(size, device="cpu", compute_type="int8")
        _MODEL_SIZE = size
    return _MODEL


@dataclass
class Word:
    text: str
    start: float
    end: float


def transcribe(path: str, model_size: str = "base") -> tuple[list[Word], str]:
    model = get_model(model_size)
    segments, _info = model.transcribe(
        path,
        language="en",
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
    )
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            words.append(Word(text=w.word.strip(), start=w.start, end=w.end))
    transcript = " ".join(w.text for w in words)
    # Whisper sometimes keeps punctuation glued to words; that's fine for display.
    return words, transcript


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def _norm(token: str) -> str:
    return re.sub(r"[^a-z']", "", token.lower())


def count_fillers(words: list[Word]) -> dict:
    """Return filler occurrences with timestamps."""
    tokens = [_norm(w.text) for w in words]
    hits = []  # (index, phrase, weight)
    used = set()

    # two-word phrases first
    for i in range(len(tokens) - 1):
        pair = f"{tokens[i]} {tokens[i+1]}"
        if pair in FILLER_PHRASES:
            hits.append((i, pair, 1.0))
            used.add(i)
            used.add(i + 1)

    for i, t in enumerate(tokens):
        if i in used:
            continue
        if t in FILLER_WORDS:
            weight = 0.5 if t in SOFT_FILLERS else 1.0
            # "so"/"well"/"okay" mostly matter at the start of a run of speech
            hits.append((i, t, weight))

    counts: dict[str, int] = {}
    weighted = 0.0
    marks = []
    for i, phrase, weight in hits:
        counts[phrase] = counts.get(phrase, 0) + 1
        weighted += weight
        marks.append({"index": i, "word": phrase, "time": round(words[i].start, 2)})

    return {
        "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "total": len(hits),
        "weighted_total": round(weighted, 1),
        "marks": marks,
    }


def pause_stats(words: list[Word], min_pause: float = 0.8) -> dict:
    pauses = []
    for a, b in zip(words, words[1:]):
        gap = b.start - a.end
        if gap >= min_pause:
            pauses.append({"after_word": a.text, "time": round(a.end, 2), "length": round(gap, 2)})
    lengths = [p["length"] for p in pauses]
    return {
        "count": len(pauses),
        "longest": max(lengths) if lengths else 0.0,
        "mean": round(statistics.mean(lengths), 2) if lengths else 0.0,
        "strategic": sum(1 for l in lengths if 0.8 <= l <= 2.5),
        "awkward": sum(1 for l in lengths if l > 3.5),
        "items": pauses[:50],
    }


def pace_stats(words: list[Word], window: float = 15.0) -> dict:
    if not words:
        return {"wpm": 0, "windows": [], "consistency": 0}
    t0, t1 = words[0].start, words[-1].end
    duration = max(t1 - t0, 1e-6)
    wpm = len(words) / duration * 60.0

    windows = []
    t = t0
    while t < t1:
        n = sum(1 for w in words if t <= w.start < t + window)
        span = min(window, t1 - t)
        if span > 3:
            windows.append({"t": round(t, 1), "wpm": round(n / span * 60.0, 1)})
        t += window

    vals = [w["wpm"] for w in windows]
    spread = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return {
        "wpm": round(wpm, 1),
        "windows": windows,
        "spread": round(spread, 1),
    }


def vocal_variety(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """Pitch + loudness variation using lightweight autocorrelation (no extra deps)."""
    if pcm.size < sr:  # under a second
        return {"pitch_mean": 0, "pitch_std": 0, "pitch_cv": 0, "loudness_dyn": 0, "voiced_ratio": 0}

    frame = int(0.04 * sr)          # 40 ms
    hop = int(0.02 * sr)            # 20 ms
    fmin, fmax = 60, 400            # plausible speech F0 range
    lag_min, lag_max = sr // fmax, sr // fmin

    pitches = []
    rms_vals = []
    for start in range(0, pcm.size - frame, hop):
        x = pcm[start:start + frame]
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
        rms_vals.append(rms)
        if rms < 0.01:              # silence
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, mode="full")[frame - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min:lag_max]
        if seg.size == 0:
            continue
        peak = int(np.argmax(seg)) + lag_min
        if ac[peak] > 0.45:         # voiced enough
            pitches.append(sr / peak)

    rms_db = 20 * np.log10(np.array(rms_vals) + 1e-9)
    active = rms_db[rms_db > rms_db.max() - 40] if rms_db.size else np.array([0.0])

    if len(pitches) < 10:
        return {"pitch_mean": 0, "pitch_std": 0, "pitch_cv": 0,
                "loudness_dyn": round(float(np.std(active)), 2), "voiced_ratio": 0}

    p = np.array(pitches)
    # trim outliers (octave errors)
    lo, hi = np.percentile(p, [5, 95])
    p = p[(p >= lo) & (p <= hi)]
    mean, std = float(np.mean(p)), float(np.std(p))
    return {
        "pitch_mean": round(mean, 1),
        "pitch_std": round(std, 1),
        "pitch_cv": round(std / mean, 3) if mean else 0,
        "loudness_dyn": round(float(np.std(active)), 2),
        "voiced_ratio": round(len(pitches) / max(1, len(rms_vals)), 3),
    }


def vocabulary_stats(transcript: str) -> dict:
    tokens = [t.lower() for t in WORD_RE.findall(transcript)]
    if not tokens:
        return {"tokens": 0, "unique": 0, "ttr": 0, "long_words": 0, "top_repeats": {}}
    unique = set(tokens)
    # moving-window TTR is fairer for longer speeches
    win = 100
    if len(tokens) > win:
        ttrs = [len(set(tokens[i:i + win])) / win for i in range(0, len(tokens) - win, win)]
        ttr = statistics.mean(ttrs)
    else:
        ttr = len(unique) / len(tokens)

    stop = set("the a an and or but of to in on for with at by is are was were be been i you he she it we they this that as not have has had do does did my your our their".split())
    content = [t for t in tokens if t not in stop and len(t) > 3]
    freq: dict[str, int] = {}
    for t in content:
        freq[t] = freq.get(t, 0) + 1
    top = dict(sorted(freq.items(), key=lambda kv: -kv[1])[:8])

    return {
        "tokens": len(tokens),
        "unique": len(unique),
        "ttr": round(ttr, 3),
        "long_words": sum(1 for t in unique if len(t) >= 9),
        "top_repeats": {k: v for k, v in top.items() if v >= 3},
    }


# ----------------------------------------------------------------------------
# Scoring + tips
# ----------------------------------------------------------------------------

def _band(x, lo_bad, lo_ok, hi_ok, hi_bad):
    """Score 0–100: full marks inside [lo_ok, hi_ok], falls off linearly outside."""
    if lo_ok <= x <= hi_ok:
        return 100.0
    if x < lo_ok:
        if x <= lo_bad:
            return 0.0
        return 100.0 * (x - lo_bad) / (lo_ok - lo_bad)
    if x >= hi_bad:
        return 0.0
    return 100.0 * (hi_bad - x) / (hi_bad - hi_ok)


def score_and_tips(minutes: float, pace: dict, fillers: dict, pauses: dict,
                   variety: dict, vocab: dict) -> dict:
    tips: list[str] = []

    # Pace: conversational sweet spot for speeches ~ 120–160 wpm
    wpm = pace["wpm"]
    s_pace = _band(wpm, 70, 115, 165, 220)
    if wpm and wpm < 115:
        tips.append(f"Your pace was {wpm:.0f} words/min — a touch slow. Aim for 120–160 wpm; slow down only for emphasis, not throughout.")
    elif wpm > 165:
        tips.append(f"Your pace was {wpm:.0f} words/min — faster than ideal. Great speakers sound unhurried; build in deliberate pauses after key points.")
    if pace["spread"] > 45:
        s_pace = max(0, s_pace - 10)
        tips.append("Your pace swung a lot between sections. Vary pace deliberately (slower for key ideas, quicker for examples), not randomly.")

    # Fillers: rate per minute
    f_rate = fillers["weighted_total"] / max(minutes, 0.1)
    s_fill = _band(f_rate, 0, 0, 2.0, 10.0)
    if f_rate > 2.0:
        top = ", ".join(f"“{k}” ×{v}" for k, v in list(fillers["counts"].items())[:3])
        tips.append(f"About {f_rate:.1f} filler words per minute ({top}). Replace them with a silent pause — silence sounds confident, fillers don't.")

    # Pauses: some strategic pauses are good; long dead air is not
    p_per_min = pauses["count"] / max(minutes, 0.1)
    s_pause = _band(p_per_min, 0, 1.0, 6.0, 14.0)
    if pauses["awkward"] > 0:
        s_pause = max(0, s_pause - 8 * pauses["awkward"])
        tips.append(f"{pauses['awkward']} pause(s) ran past 3.5 s. If you lose your thread, bridge with a signpost — “which brings me to…” — rather than dead air.")
    if p_per_min < 1.0 and minutes > 0.5:
        tips.append("Almost no pauses detected. Pausing for a beat after an important sentence is the single cheapest upgrade to sounding authoritative.")

    # Vocal variety: pitch coefficient of variation ~0.10–0.30 is lively
    cv = variety["pitch_cv"]
    s_var = _band(cv, 0.02, 0.10, 0.35, 0.55) if cv else 50.0
    if 0 < cv < 0.10:
        tips.append("Delivery trended monotone. Try 'landing' the last word of key sentences with a pitch drop, and lift your pitch on questions.")
    elif cv > 0.40:
        tips.append("Pitch varied a lot — energetic, but check it doesn't read as sing-song. Anchor important lines in a lower, steadier register.")

    # Vocabulary: richness + repetition
    s_vocab = min(100.0, vocab["ttr"] * 160 + min(vocab["long_words"], 10) * 2)
    if vocab["top_repeats"]:
        worst = next(iter(vocab["top_repeats"].items()))
        tips.append(f"You leaned on “{worst[0]}” {worst[1]} times. Prepare two or three synonyms for your topic's key nouns before speaking.")

    weights = {"pace": 0.25, "fillers": 0.25, "pauses": 0.15, "variety": 0.20, "vocabulary": 0.15}
    subs = {"pace": s_pace, "fillers": s_fill, "pauses": s_pause, "variety": s_var, "vocabulary": s_vocab}
    overall = sum(subs[k] * w for k, w in weights.items())

    if not tips:
        tips.append("Strong, controlled delivery. Next: rehearse the same piece and try to raise vocal variety while keeping fillers at zero.")

    return {
        "overall": round(overall),
        "subscores": {k: round(v) for k, v in subs.items()},
        "tips": tips,
    }


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def analyze_file(path: str, model_size: str = "base") -> dict:
    pcm = decode_audio(path)
    duration = pcm.size / SAMPLE_RATE
    words, transcript = transcribe(path, model_size=model_size)

    if not words:
        return {
            "ok": False,
            "error": "No speech detected. Check your microphone level and try again.",
            "duration": round(duration, 1),
        }

    minutes = (words[-1].end - words[0].start) / 60.0
    pace = pace_stats(words)
    fillers = count_fillers(words)
    pauses = pause_stats(words)
    variety = vocal_variety(pcm)
    vocab = vocabulary_stats(transcript)
    scores = score_and_tips(minutes, pace, fillers, pauses, variety, vocab)

    return {
        "ok": True,
        "duration": round(duration, 1),
        "spoken_minutes": round(minutes, 2),
        "transcript": transcript,
        "words": [asdict(w) for w in words],
        "pace": pace,
        "fillers": fillers,
        "pauses": pauses,
        "variety": variety,
        "vocabulary": vocab,
        "scores": scores,
    }
