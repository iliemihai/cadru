"""Module 3A: Podcast Audio Synthesis & Broadcast Mastering (Master Plan v7.0).

Synthesizes 2-host podcast dialogue (Maya + Liam) with:
- Pluggable TTS chain: Kokoro-82M via ``mlx_audio`` -> ``kokoro`` / ``kokoro_onnx`` ->
  guaranteed macOS ``/usr/bin/say`` fallback (zero-failure audio).
- Host voice lock: Host A (Maya, Enthusiastic Female) = ``af_heart`` (Grade A, 1.02x),
  Host B (Liam, Analytical Male) = ``am_fenrir`` / ``bm_fable`` (Grade C+, 0.97x).
  Explicitly blocks ``am_adam`` (Grade F+).
- Pronunciation normalizer + 260-char sentence chunker (protects Kokoro 510-phoneme cap)
  joined with 110ms natural breath pauses.
- Per-turn WAV caching keyed by ``(provider, voice, speed, text)`` for instant single-turn edits.
- Sample-exact 24,000 Hz mono float32 NumPy stitcher (0.00ms cumulative drift) with:
  - -45dB dead-air trimming (25ms tail preserved)
  - Per-speaker RMS loudness matching (``target_rms=0.085``)
  - Dynamic gap policy (+460ms on visual slot change, -45ms crossfaded micro-overlap on
    quick reactions/challenges, +200ms normal handoff)
  - Ultra-subtle -54dB pink studio room tone
- FFmpeg EBU R128 broadcast mastering (``loudnorm=I=-16:TP=-1.5:LRA=11``) to CBR 192k MP3,
  200-bucket normalized waveform peaks, WebVTT subtitles, and ``turn_timings.json``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Locked Host Configuration
# ---------------------------------------------------------------------------

SAMPLE_RATE = 24_000
TARGET_RMS = 0.085
SILENCE_DB = -45.0
SILENCE_THRESHOLD = 10.0 ** (SILENCE_DB / 20.0)  # ~0.005623
TRIM_KEEP_TAIL_MS = 25
CHUNK_BREATH_MS = 110
MAX_CHUNK_CHARS = 260
ROOM_TONE_DB = -54.0
ROOM_TONE_RMS = 10.0 ** (ROOM_TONE_DB / 20.0)  # ~0.001995

GAP_VISUAL_CHANGE_MS = 340
GAP_MICRO_OVERLAP_MS = -85
GAP_NORMAL_MS = 145
EPISODE_TAIL_MS = 250

DEFAULT_VOICE_A = "af_heart"
DEFAULT_VOICE_B = "am_fenrir"
BANNED_VOICES = frozenset({"am_adam"})

DEFAULT_SPEAKER_SPEEDS: dict[str, float] = {
    "A": 1.03,
    "B": 0.98,
}

# Dynamic per-speech-act Kokoro prosody speed offsets for livelier banter
SPEECH_ACT_SPEED_DELTA: dict[str, float] = {
    "react": 0.04,
    "joke": 0.04,
    "hook": 0.02,
    "challenge": 0.02,
    "question": 0.01,
    "callback": 0.01,
    "explain": 0.00,
    "synthesize": -0.03,
}

# Prefixes that signal natural quick interjections / overlaps
_OVERLAP_PREFIXES = (
    "wait—",
    "wait-",
    "wait,",
    "wait ",
    "hold on",
    "exactly",
    "no way",
    "whoa",
    "oh,",
    "oh!",
    "fair",
    "totally",
    "sure,",
    "okay,",
    "yeah,",
    "right—",
    "right,",
    "right!",
    "right.",
    "right ",
)

_OVERLAP_SPEECH_ACTS = frozenset({"react", "challenge"})

_SMALL_NUM_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}

# Module-level lazy caches for models and macOS voices
_MODEL_LOCK = threading.Lock()
_MLX_KOKORO_MODEL: Any = None
_KOKORO_PIPELINES: dict[str, Any] = {}
_KOKORO_ONNX_MODEL: Any = None
_SAY_VOICES_CACHE: set[str] | None = None

_DEFAULT_KOKORO_ONNX_DIR = Path.home() / ".cache" / "kokoro_onnx"
_DEFAULT_KOKORO_ONNX_MODEL = _DEFAULT_KOKORO_ONNX_DIR / "kokoro-v1.0.onnx"
_DEFAULT_KOKORO_ONNX_VOICES = _DEFAULT_KOKORO_ONNX_DIR / "voices-v1.0.bin"


# ---------------------------------------------------------------------------
# Voice Validation & Binary Helpers
# ---------------------------------------------------------------------------


def sanitize_voice(voice: str | None, speaker: str) -> str:
    """Validate and sanitize Kokoro voice IDs, explicitly blocking ``am_adam``."""
    sp = (speaker or "A").strip().upper()
    default_voice = DEFAULT_VOICE_A if sp == "A" else DEFAULT_VOICE_B
    cleaned = str(voice or "").strip()
    if not cleaned:
        return default_voice
    if cleaned.lower() in BANNED_VOICES:
        logger.warning(
            "Voice '%s' is blocked (Grade F+); substituting '%s' for speaker %s.",
            cleaned,
            default_voice,
            sp,
        )
        return default_voice
    return cleaned


def _find_binary(name: str, fallbacks: tuple[str, ...] = ()) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in fallbacks:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _ffmpeg_bin() -> str:
    return _find_binary("ffmpeg", ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")) or "ffmpeg"


def _ffprobe_bin() -> str:
    return _find_binary("ffprobe", ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe")) or "ffprobe"


def _say_bin() -> str | None:
    return _find_binary("say", ("/usr/bin/say",))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Pronunciation Normalizer & 260-Char Sentence Chunker
# ---------------------------------------------------------------------------


def _replace_half_hours(match: re.Match[str]) -> str:
    whole = int(match.group(1))
    word = _SMALL_NUM_WORDS.get(whole, str(whole))
    return f"{word} and a half hours"


def _replace_hours(match: re.Match[str]) -> str:
    raw = match.group(1)
    try:
        val = float(raw)
        if abs(val - 1.0) < 1e-6:
            return "one hour"
        if val.is_integer():
            iv = int(val)
            return f"{_SMALL_NUM_WORDS.get(iv, str(iv))} hours"
    except ValueError:
        pass
    return f"{raw} hours"


def normalize_speech_text(text: str) -> str:
    """Normalize text for crisp TTS pronunciation while preserving natural pacing."""
    if not text:
        return ""

    s = str(text)

    # Strip markdown links [label](url) -> label
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Strip markdown headings, bold/italic/code markers
    s = re.sub(r"(?m)^\s*#{1,6}\s+", "", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", s)
    s = s.replace("*", "").replace("#", "")

    # Normalize typography
    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2026", ", ")
        .replace("...", ", ")
    )
    # Convert arrows and math symbols into spoken English
    s = re.sub(r"\s*(?:→|->|=>)\s*", " to ", s)
    s = s.replace("±", " plus or minus ")
    s = re.sub(r"(\d)\s*×\s*(\d)", r"\1 by \2", s)
    s = re.sub(r"(?<!\w)~(\d)", r"about \1", s)

    # Durations & video resolutions
    s = re.sub(r"\b(\d+)\.5\s*(?:h|hr|hrs)\b", _replace_half_hours, s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:h|hr|hrs)\b", _replace_hours, s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)m\b", lambda m: f"{m.group(1)} minutes", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)ms\b", r"\1 milliseconds", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(2160|1440|1080|720|480|360)p\b", r"\1 p", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(4|8)K\b", r"\1 K", s)
    s = re.sub(r"\b(\d+)\s*fps\b", r"\1 frames per second", s, flags=re.IGNORECASE)

    # Frequency / scientific units
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*THz\b", r"\1 terahertz", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*GHz\b", r"\1 gigahertz", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*MHz\b", r"\1 megahertz", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*kHz\b", r"\1 kilohertz", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*Hz\b", r"\1 hertz", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*km\b", r"\1 kilometers", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*x\b", r"\1 times", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", s)

    # Common tech acronyms spoken letter-by-letter cleanly
    acronym_replacements = [
        (r"\bAI\b", "A I"),
        (r"\bAPIs\b", "A P Is"),
        (r"\bAPI\b", "A P I"),
        (r"\bUI\b", "U I"),
        (r"\bUX\b", "U X"),
        (r"\bLLMs\b", "L L Ms"),
        (r"\bLLM\b", "L L M"),
        (r"\bGPUs\b", "G P Us"),
        (r"\bGPU\b", "G P U"),
        (r"\bCPUs\b", "C P Us"),
        (r"\bCPU\b", "C P U"),
        (r"\bURLs\b", "U R Ls"),
        (r"\bURL\b", "U R L"),
        (r"\bHTML\b", "H T M L"),
        (r"\bCSS\b", "C S S"),
        (r"\bSVG\b", "S V G"),
        (r"\bOCR\b", "O C R"),
        (r"\bASR\b", "A S R"),
        (r"\bTTS\b", "T T S"),
        (r"\bMP4\b", "M P 4"),
        (r"\bMP3\b", "M P 3"),
        (r"\bPiP\b", "picture in picture"),
        (r"\bJSON\b", "J-son"),
    ]
    for pat, repl in acronym_replacements:
        s = re.sub(pat, repl, s)

    # Em-dash pacing: space-buffered comma-pause works reliably across Kokoro & say
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def chunk_speech_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split normalized speech text into natural chunks ``<= max_chars`` (protects Kokoro 510-phoneme limit)."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    buf = ""

    def _flush() -> None:
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    def _split_long_unit(unit: str) -> list[str]:
        if len(unit) <= max_chars:
            return [unit]
        # Try splitting on clause delimiters (; : ,)
        clauses = re.split(r"(?<=[;:,])\s+", unit)
        out: list[str] = []
        sub = ""
        for cl in clauses:
            if len(cl) > max_chars:
                if sub:
                    out.append(sub.strip())
                    sub = ""
                # Word-level wrap
                words = cl.split()
                wbuf = ""
                for w in words:
                    cand = f"{wbuf} {w}".strip() if wbuf else w
                    if len(cand) <= max_chars:
                        wbuf = cand
                    else:
                        if wbuf:
                            out.append(wbuf)
                        wbuf = w[:max_chars] if len(w) > max_chars else w
                if wbuf:
                    out.append(wbuf)
            else:
                cand = f"{sub} {cl}".strip() if sub else cl
                if len(cand) <= max_chars:
                    sub = cand
                else:
                    if sub:
                        out.append(sub.strip())
                    sub = cl
        if sub.strip():
            out.append(sub.strip())
        return out

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            _flush()
            chunks.extend(_split_long_unit(sent))
            continue
        cand = f"{buf} {sent}".strip() if buf else sent
        if len(cand) <= max_chars:
            buf = cand
        else:
            _flush()
            buf = sent
    _flush()
    return chunks


# ---------------------------------------------------------------------------
# WAV I/O (scipy / stdlib wave — works with or without soundfile)
# ---------------------------------------------------------------------------


def _write_wav_float32(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono float32 audio cleanly as 16-bit PCM WAV (universal compatibility)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    os.replace(tmp, path)


def _read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV file into mono float32 numpy array."""
    try:
        from scipy.io import wavfile  # type: ignore

        sr, data = wavfile.read(str(path))
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.floating):
            arr = data.astype(np.float32)
        elif data.dtype == np.int16:
            arr = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            arr = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            arr = (data.astype(np.float32) - 128.0) / 128.0
        else:
            arr = data.astype(np.float32)
        return arr.reshape(-1), int(sr)
    except Exception:
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        return arr.reshape(-1), int(sr)


def _resample_if_needed(samples: np.ndarray, src_sr: int, dst_sr: int = SAMPLE_RATE) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return np.asarray(samples, dtype=np.float32)
    try:
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(int(src_sr), int(dst_sr))
        up = int(dst_sr) // g
        down = int(src_sr) // g
        return resample_poly(samples, up, down).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(len(samples) * float(dst_sr) / float(src_sr))))
        xp = np.linspace(0.0, 1.0, len(samples), endpoint=False)
        x = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x, xp, samples).astype(np.float32)


# ---------------------------------------------------------------------------
# Pluggable TTS Chain (mlx_audio Kokoro -> kokoro / kokoro_onnx -> macOS say)
# ---------------------------------------------------------------------------


def _available_say_voices() -> set[str]:
    global _SAY_VOICES_CACHE
    if _SAY_VOICES_CACHE is not None:
        return _SAY_VOICES_CACHE
    say = _say_bin()
    voices: set[str] = set()
    if say:
        try:
            res = subprocess.run(
                [say, "-v", "?"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            for line in res.stdout.splitlines():
                m = re.match(r"^(.+?)\s+[a-z]{2}[_-][A-Z]{2}\s+#", line)
                if m:
                    voices.add(m.group(1).strip())
        except Exception:
            pass
    _SAY_VOICES_CACHE = voices
    return voices


def _pick_say_voice_and_rate(speaker: str, voice_hint: str) -> tuple[str | None, int]:
    """Select the cleanest installed macOS say voice & WPM rate for Host A / Host B."""
    avail = _available_say_voices()
    sp = (speaker or "A").strip().upper()
    if sp == "A":
        rate = 192
        candidates = ["Samantha", "Shelley (English (US))", "Karen", "Sandy (English (US))", "Flo (English (US))"]
    else:
        rate = 178
        if (voice_hint or "").startswith("b"):
            candidates = ["Daniel", "Reed (English (UK))", "Rocko (English (UK))", "Alex", "Reed (English (US))"]
        else:
            candidates = ["Daniel", "Alex", "Reed (English (US))", "Rocko (English (US))", "Eddy (English (US))"]

    for cand in candidates:
        if cand in avail:
            return cand, rate
    return (None, rate)


def _try_load_mlx_kokoro() -> Any | None:
    global _MLX_KOKORO_MODEL
    if _MLX_KOKORO_MODEL is not None:
        return _MLX_KOKORO_MODEL
    with _MODEL_LOCK:
        if _MLX_KOKORO_MODEL is not None:
            return _MLX_KOKORO_MODEL
        try:
            from mlx_audio.tts.utils import load_model  # type: ignore

            _MLX_KOKORO_MODEL = load_model("mlx-community/Kokoro-82M-bf16")
            return _MLX_KOKORO_MODEL
        except Exception as exc:
            logger.debug("mlx_audio Kokoro unavailable: %s", exc)
            return None


def _try_load_kokoro_pipeline(lang_code: str) -> Any | None:
    if lang_code in _KOKORO_PIPELINES:
        return _KOKORO_PIPELINES[lang_code]
    with _MODEL_LOCK:
        if lang_code in _KOKORO_PIPELINES:
            return _KOKORO_PIPELINES[lang_code]
        try:
            from kokoro import KPipeline  # type: ignore

            pipe = KPipeline(lang_code=lang_code)
            _KOKORO_PIPELINES[lang_code] = pipe
            return pipe
        except Exception as exc:
            logger.debug("kokoro KPipeline unavailable: %s", exc)
            return None


def _resolve_kokoro_onnx_paths() -> tuple[Path, Path] | None:
    """Locate Kokoro ONNX model & voices weights via env vars or ``~/.cache/kokoro_onnx/``."""
    env_m = os.environ.get("KOKORO_ONNX_MODEL", "").strip()
    env_v = os.environ.get("KOKORO_ONNX_VOICES", "").strip()
    candidates: list[tuple[Path, Path]] = []
    if env_m and env_v:
        candidates.append((Path(env_m).expanduser(), Path(env_v).expanduser()))
    candidates.append((_DEFAULT_KOKORO_ONNX_MODEL, _DEFAULT_KOKORO_ONNX_VOICES))
    for model_p, voices_p in candidates:
        if model_p.is_file() and voices_p.is_file():
            return model_p, voices_p
    return None


def _try_load_kokoro_onnx() -> Any | None:
    global _KOKORO_ONNX_MODEL
    if _KOKORO_ONNX_MODEL is not None:
        return _KOKORO_ONNX_MODEL
    paths = _resolve_kokoro_onnx_paths()
    if paths is None:
        return None
    with _MODEL_LOCK:
        if _KOKORO_ONNX_MODEL is not None:
            return _KOKORO_ONNX_MODEL
        try:
            from kokoro_onnx import Kokoro  # type: ignore

            model_p, voices_p = paths
            _KOKORO_ONNX_MODEL = Kokoro(str(model_p), str(voices_p))
            return _KOKORO_ONNX_MODEL
        except Exception as exc:
            logger.debug("kokoro_onnx unavailable: %s", exc)
            return None


def detect_available_tts_provider(requested: str = "auto") -> str:
    """Resolve the active TTS backend given ``requested`` ('auto', 'kokoro', 'say')."""
    req = (requested or "auto").strip().lower()
    if req == "say":
        return "macos_say"

    # 1. Try mlx_audio Kokoro first
    try:
        import mlx_audio  # type: ignore  # noqa: F401

        if _try_load_mlx_kokoro() is not None:
            return "mlx_kokoro"
    except Exception:
        pass

    # 2. Try kokoro_onnx (pre-cached at ~/.cache/kokoro_onnx/ or env vars)
    try:
        import kokoro_onnx  # type: ignore  # noqa: F401

        if _try_load_kokoro_onnx() is not None:
            return "kokoro_onnx"
    except Exception:
        pass

    # 3. Try kokoro PyTorch/KPipeline
    try:
        import kokoro  # type: ignore  # noqa: F401

        if _try_load_kokoro_pipeline("a") is not None:
            return "kokoro"
    except Exception:
        pass

    if _say_bin():
        if req == "kokoro":
            logger.warning("Requested tts_provider='kokoro' but Kokoro is not ready; falling back to macOS 'say'.")
        return "macos_say"

    return "sine_fallback"


def _synth_chunk_mlx_kokoro(chunk: str, voice: str, speed: float) -> np.ndarray:
    model = _try_load_mlx_kokoro()
    if model is None:
        raise RuntimeError("mlx_audio Kokoro model could not be loaded")
    lang_code = "b" if voice.startswith("b") else "a"
    pieces: list[np.ndarray] = []
    gen = model.generate(text=chunk, voice=voice, speed=speed, lang_code=lang_code)
    for item in gen:
        audio = getattr(item, "audio", item)
        sr = int(getattr(item, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sr != SAMPLE_RATE:
            arr = _resample_if_needed(arr, sr, SAMPLE_RATE)
        if len(arr) > 0:
            pieces.append(arr)
    if not pieces:
        return np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate(pieces).astype(np.float32)


def _synth_chunk_kokoro(chunk: str, voice: str, speed: float) -> np.ndarray:
    lang_code = "b" if voice.startswith("b") else "a"
    pipe = _try_load_kokoro_pipeline(lang_code)
    if pipe is None:
        raise RuntimeError("kokoro KPipeline unavailable")
    pieces: list[np.ndarray] = []
    for result in pipe(chunk, voice=voice, speed=speed):
        if isinstance(result, tuple) and len(result) >= 3:
            audio = result[2]
        else:
            audio = getattr(result, "audio", result)
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(arr) > 0:
            pieces.append(arr)
    if not pieces:
        return np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate(pieces).astype(np.float32)


def _synth_chunk_kokoro_onnx(chunk: str, voice: str, speed: float) -> np.ndarray:
    ko = _try_load_kokoro_onnx()
    if ko is None:
        raise RuntimeError("kokoro_onnx model could not be loaded")
    lang = "en-gb" if voice.startswith("b") else "en-us"
    samples, sr = ko.create(chunk, voice=voice, speed=speed, lang=lang)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    return _resample_if_needed(arr, int(sr), SAMPLE_RATE)


def _synth_chunk_macos_say(chunk: str, speaker: str, voice_hint: str) -> np.ndarray:
    say = _say_bin()
    if not say:
        raise RuntimeError("/usr/bin/say not found on system")
    say_voice, rate = _pick_say_voice_and_rate(speaker, voice_hint)
    ffmpeg = _ffmpeg_bin()
    with tempfile.TemporaryDirectory(prefix="pod_say_") as tmpdir:
        tmp = Path(tmpdir)
        txt_path = tmp / "input.txt"
        aiff_path = tmp / "out.aiff"
        wav_path = tmp / "out.wav"
        txt_path.write_text(chunk, encoding="utf-8")

        cmd = [say]
        if say_voice:
            cmd.extend(["-v", say_voice])
        cmd.extend(["-r", str(rate), "-f", str(txt_path), "-o", str(aiff_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0 or not aiff_path.is_file():
            # Retry without explicit voice flag
            fallback_cmd = [say, "-r", str(rate), "-f", str(txt_path), "-o", str(aiff_path)]
            proc2 = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc2.returncode != 0 or not aiff_path.is_file():
                raise RuntimeError(f"macOS say failed: {proc2.stderr or proc.stderr}")

        ff_cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(aiff_path),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        ff_proc = subprocess.run(ff_cmd, capture_output=True, text=True, timeout=60, check=False)
        if ff_proc.returncode != 0 or not wav_path.is_file():
            raise RuntimeError(f"ffmpeg AIFF->WAV conversion failed: {ff_proc.stderr}")

        arr, sr = _read_wav_float32(wav_path)
        return _resample_if_needed(arr, sr, SAMPLE_RATE)


def _synth_chunk_sine_fallback(chunk: str, speaker: str) -> np.ndarray:
    """Last-resort deterministic synthetic speech-duration placeholder if no TTS binary exists."""
    words = max(2, len(chunk.split()))
    dur_s = max(0.6, min(12.0, words / 2.8))
    n = int(dur_s * SAMPLE_RATE)
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    base_hz = 220.0 if (speaker or "A").upper() == "A" else 145.0
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.2 * t)
    sig = 0.08 * env * np.sin(2.0 * np.pi * base_hz * t)
    return sig.astype(np.float32)


def _apply_micro_fades(arr: np.ndarray, fade_ms: float = 5.0) -> np.ndarray:
    n = len(arr)
    if n < 8:
        return arr
    fade_n = min(int(round(fade_ms * SAMPLE_RATE / 1000.0)), n // 4)
    if fade_n <= 1:
        return arr
    out = arr.copy()
    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    out[:fade_n] *= ramp
    out[-fade_n:] *= ramp[::-1]
    return out


def _synthesize_turn_waveform(
    text: str,
    *,
    speaker: str,
    voice: str,
    speed: float,
    provider: str,
) -> tuple[np.ndarray, str]:
    """Synthesize a single turn (normalized + chunked <=260 chars + 110ms breath joins)."""
    norm_text = normalize_speech_text(text)
    chunks = chunk_speech_text(norm_text, max_chars=MAX_CHUNK_CHARS)
    if not chunks:
        return np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32), provider

    breath = np.zeros(int(round(CHUNK_BREATH_MS * SAMPLE_RATE / 1000.0)), dtype=np.float32)
    rendered_chunks: list[np.ndarray] = []
    actual_provider = provider

    for ch in chunks:
        audio: np.ndarray | None = None
        if actual_provider == "mlx_kokoro":
            try:
                audio = _synth_chunk_mlx_kokoro(ch, voice, speed)
            except Exception as exc:
                logger.warning("mlx_kokoro chunk failed (%s); falling back to kokoro_onnx/say.", exc)
                actual_provider = "kokoro_onnx" if _try_load_kokoro_onnx() is not None else "macos_say"
        if audio is None and actual_provider == "kokoro_onnx":
            try:
                audio = _synth_chunk_kokoro_onnx(ch, voice, speed)
            except Exception as exc:
                logger.warning("kokoro_onnx chunk failed (%s); failing open to macOS say.", exc)
                actual_provider = "macos_say"
        if audio is None and actual_provider == "kokoro":
            try:
                audio = _synth_chunk_kokoro(ch, voice, speed)
            except Exception as exc:
                logger.warning("kokoro chunk failed (%s); failing open to macOS say.", exc)
                actual_provider = "macos_say"
        if audio is None and actual_provider == "macos_say":
            try:
                audio = _synth_chunk_macos_say(ch, speaker, voice)
            except Exception as exc:
                logger.warning("macOS say failed (%s); using sine fallback.", exc)
                actual_provider = "sine_fallback"
        if audio is None:
            audio = _synth_chunk_sine_fallback(ch, speaker)

        rendered_chunks.append(_apply_micro_fades(np.asarray(audio, dtype=np.float32), fade_ms=5.0))

    if len(rendered_chunks) == 1:
        return rendered_chunks[0], actual_provider

    stitched_parts: list[np.ndarray] = []
    for idx, part in enumerate(rendered_chunks):
        if idx > 0:
            stitched_parts.append(breath)
        stitched_parts.append(part)
    return np.concatenate(stitched_parts).astype(np.float32), actual_provider


# ---------------------------------------------------------------------------
# Signal Processing & Sample-Exact NumPy Stitcher
# ---------------------------------------------------------------------------


def _trim_dead_air(samples: np.ndarray, *, threshold: float = SILENCE_THRESHOLD, keep_tail_ms: int = TRIM_KEEP_TAIL_MS) -> np.ndarray:
    """Trim leading/trailing silence below ``-45 dB``, keeping ``keep_tail_ms`` on each side."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return np.zeros(int(0.2 * SAMPLE_RATE), dtype=np.float32)

    # Remove DC offset first
    arr = arr - float(np.mean(arr))
    active = np.flatnonzero(np.abs(arr) >= threshold)
    if len(active) == 0:
        return arr[: min(len(arr), int(0.35 * SAMPLE_RATE))].copy()

    pad = int(round(keep_tail_ms * SAMPLE_RATE / 1000.0))
    start = max(0, int(active[0]) - pad)
    end = min(len(arr), int(active[-1]) + 1 + pad)
    trimmed = arr[start:end].copy()
    return _apply_micro_fades(trimmed, fade_ms=6.0)


def _match_rms(samples: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    """Normalize active RMS cleanly to ``target_rms`` with gentle peak protection."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr
    active = arr[np.abs(arr) >= SILENCE_THRESHOLD]
    rms = float(np.sqrt(np.mean(active * active))) if len(active) >= 64 else float(np.sqrt(np.mean(arr * arr)))
    if rms < 1e-6:
        return arr
    gain = min(6.0, max(0.15, target_rms / rms))
    scaled = arr * gain
    # Soft-clip only above 0.90 to preserve dynamics without digital clipping
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.92:
        scaled = np.tanh(scaled / 0.92) * 0.92
    return scaled.astype(np.float32)


def _should_micro_overlap(turn: dict[str, Any], prev_turn: dict[str, Any]) -> bool:
    """Determine if ``turn`` should micro-overlap (-45ms) the previous turn."""
    # Never overlap the same speaker with themselves
    if str(turn.get("speaker", "")).upper() == str(prev_turn.get("speaker", "")).upper():
        return False
    act = str(turn.get("speech_act", "")).strip().lower()
    if act in _OVERLAP_SPEECH_ACTS:
        return True
    txt = str(turn.get("text", "")).strip().lstrip('"\'“‘').lower()
    for prefix in _OVERLAP_PREFIXES:
        if txt.startswith(prefix):
            return True
    return False


def _generate_pink_room_tone(n_samples: int, rms_target: float = ROOM_TONE_RMS, seed: int = 202607) -> np.ndarray:
    """Generate deterministic -54dB pink studio room tone via 1/f spectral shaping."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
    # 1/sqrt(f) amplitude shaping -> 1/f power spectrum (pink noise), rolled off below 40Hz
    scale = np.ones_like(freqs, dtype=np.float32)
    mask = freqs > 40.0
    scale[mask] = 1.0 / np.sqrt(freqs[mask] / 40.0)
    scale[freqs <= 25.0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n_samples).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(pink * pink))) + 1e-12
    pink = pink * (rms_target / cur_rms)
    return _apply_micro_fades(pink, fade_ms=80.0)


def compute_waveform_peaks(samples: np.ndarray, num_buckets: int = 200) -> list[float]:
    """Compute ``num_buckets`` normalized waveform peak buckets in ``0.0..1.0``."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) == 0 or num_buckets <= 0:
        return [0.0] * max(0, num_buckets)
    abs_arr = np.abs(arr)
    global_max = float(np.max(abs_arr))
    if global_max < 1e-6:
        return [0.0] * num_buckets

    edges = np.linspace(0, len(abs_arr), num_buckets + 1, dtype=np.int64)
    peaks: list[float] = []
    for i in range(num_buckets):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            peaks.append(0.0)
        else:
            # 95th percentile gives a cleaner visual envelope than raw single-sample spikes
            val = float(np.percentile(abs_arr[lo:hi], 95)) / global_max
            peaks.append(round(min(1.0, max(0.0, val)), 4))
    return peaks


# ---------------------------------------------------------------------------
# WebVTT Generation & Broadcast Mastering
# ---------------------------------------------------------------------------


def format_vtt_timestamp(ms: int) -> str:
    """Format milliseconds as WebVTT timestamp ``HH:MM:SS.mmm``."""
    clamped = max(0, int(ms))
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def write_webvtt(turns_with_timings: list[dict[str, Any]], out_path: Path) -> Path:
    """Write clean non-overlapping WebVTT captions with speaker labels."""
    lines: list[str] = ["WEBVTT", ""]
    prev_end = 0
    for idx, turn in enumerate(turns_with_timings):
        start_ms = max(prev_end, int(turn.get("start_ms", 0)))
        end_ms = int(turn.get("end_ms", start_ms + 500))
        if idx + 1 < len(turns_with_timings):
            next_start = int(turns_with_timings[idx + 1].get("start_ms", end_ms))
            if next_start > start_ms:
                end_ms = min(end_ms, next_start)
        if end_ms <= start_ms:
            end_ms = start_ms + 100
        prev_end = end_ms

        sp_name = str(turn.get("speaker_name") or ("Maya" if str(turn.get("speaker", "A")).upper() == "A" else "Liam"))
        text = re.sub(r"\s+", " ", str(turn.get("text") or "")).strip()
        if not text:
            continue
        lines.append(f"{idx + 1}")
        lines.append(f"{format_vtt_timestamp(start_ms)} --> {format_vtt_timestamp(end_ms)}")
        lines.append(f"{sp_name}: {text}")
        lines.append("")

    _atomic_write_text(out_path, "\n".join(lines))
    return out_path


def _master_to_mp3(stitched_wav: Path, out_mp3: Path) -> None:
    """Apply EBU R128 broadcast loudnorm (-16 LUFS) and encode CBR 192k MP3."""
    ffmpeg = _ffmpeg_bin()
    tmp_mp3 = out_mp3.with_suffix(".tmp.mp3")
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(stitched_wav),
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar",
        "44100",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "192k",
        str(tmp_mp3),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0 or not tmp_mp3.is_file():
        # Retry without loudnorm if an exotic audio edge case rejects loudnorm
        logger.warning("ffmpeg loudnorm pass failed (%s); retrying direct CBR 192k encode.", proc.stderr)
        cmd_fallback = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(stitched_wav),
            "-ar",
            "44100",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(tmp_mp3),
        ]
        proc2 = subprocess.run(cmd_fallback, capture_output=True, text=True, timeout=300, check=False)
        if proc2.returncode != 0 or not tmp_mp3.is_file():
            raise RuntimeError(f"ffmpeg MP3 mastering failed: {proc2.stderr or proc.stderr}")
    os.replace(tmp_mp3, out_mp3)


def _probe_audio_duration_ms(path: Path) -> int | None:
    ffprobe = _ffprobe_bin()
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(round(float(proc.stdout.strip()) * 1000.0))
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def synthesize_podcast_audio(
    turns_doc: dict[str, Any],
    out_dir: Path | str,
    *,
    tts_provider: str = "auto",
    voice_a: str = DEFAULT_VOICE_A,
    voice_b: str = DEFAULT_VOICE_B,
    force: bool = False,
    progress_cb: Callable | None = None,
) -> dict[str, Any]:
    """Synthesize, stitch, and broadcast-master 2-host podcast audio with sample-exact timings.

    Args:
        turns_doc: Dialogue document containing ``turns`` (from ``podcast_dialogue.py``).
        out_dir: Output directory (e.g. ``runs/<slug>/podcast_v7``).
        tts_provider: ``"auto"`` | ``"kokoro"`` | ``"say"``.
        voice_a: Host A (Maya) Kokoro voice ID (default ``"af_heart"``).
        voice_b: Host B (Liam) Kokoro voice ID (default ``"am_fenrir"``; ``"am_adam"`` blocked).
        force: If True, bypass all per-turn and output caches.
        progress_cb: Optional progress callback ``(pct, stage, message)`` or ``(message,)``.

    Returns:
        ``turn_timings.json`` payload dict with exact sample-derived timings,
        200-bucket ``waveform_peaks``, ``mp3_path``, and ``vtt_path``.
    """
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    turns_wav_dir = out_path / "turns_wav"
    turns_wav_dir.mkdir(parents=True, exist_ok=True)

    timings_json_path = out_path / "turn_timings.json"
    stitched_wav_path = out_path / "stitched.wav"
    mp3_path = out_path / "podcast.mp3"
    vtt_path = out_path / "subtitles.vtt"

    safe_voice_a = sanitize_voice(voice_a, "A")
    safe_voice_b = sanitize_voice(voice_b, "B")
    voices_map = {"A": safe_voice_a, "B": safe_voice_b}

    raw_turns: list[dict[str, Any]] = list(turns_doc.get("turns") or [])
    if not raw_turns:
        raise ValueError("turns_doc['turns'] is empty; cannot synthesize podcast audio.")

    def _emit_progress(pct: int, msg: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(pct, "audio", msg)
        except TypeError:
            try:
                progress_cb(msg)
            except Exception:
                pass
        except Exception:
            pass

    active_provider = detect_available_tts_provider(tts_provider)

    # Build deterministic signature over entire episode for top-level cache check
    episode_sig_payload = {
        "provider": active_provider,
        "voices": voices_map,
        "turns": [
            {
                "turn_id": t.get("turn_id"),
                "speaker": t.get("speaker"),
                "text": t.get("text"),
                "visual_slot_id": t.get("visual_slot_id"),
                "speech_act": t.get("speech_act"),
                "callback_ref_slot_id": t.get("callback_ref_slot_id"),
            }
            for t in raw_turns
        ],
    }
    episode_hash = hashlib.sha256(
        json.dumps(episode_sig_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]

    if (
        not force
        and timings_json_path.is_file()
        and mp3_path.is_file()
        and vtt_path.is_file()
    ):
        try:
            cached = json.loads(timings_json_path.read_text(encoding="utf-8"))
            if (
                cached.get("schema_version") == 1
                and cached.get("episode_hash") == episode_hash
                and len(cached.get("turns") or []) == len(raw_turns)
            ):
                _emit_progress(100, "Reused cached podcast audio & timings.")
                return cached
        except Exception:
            pass

    _emit_progress(5, f"Synthesizing {len(raw_turns)} dialogue turns via {active_provider}...")

    # 1. Per-turn synthesis with content-addressed WAV caching
    turn_clips: list[np.ndarray] = []
    providers_seen: list[str] = []

    for idx, turn in enumerate(raw_turns):
        turn_id = str(turn.get("turn_id") or f"T{idx + 1:02d}")
        speaker = str(turn.get("speaker") or ("A" if idx % 2 == 0 else "B")).strip().upper()
        if speaker not in ("A", "B"):
            speaker = "A"
        voice = voices_map[speaker]
        act_key = str(turn.get("speech_act") or "").strip().lower()
        speed = round(
            max(0.88, min(1.16, DEFAULT_SPEAKER_SPEEDS[speaker] + SPEECH_ACT_SPEED_DELTA.get(act_key, 0.0))),
            3,
        )
        text = str(turn.get("text") or "").strip()

        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "provider": active_provider,
                    "voice": voice,
                    "speed": speed,
                    "text": text,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:20]

        wav_file = turns_wav_dir / f"{turn_id}.wav"
        meta_file = turns_wav_dir / f"{turn_id}.meta.json"

        loaded_cached = False
        if not force and wav_file.is_file() and meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if meta.get("cache_key") == cache_key:
                    clip, sr = _read_wav_float32(wav_file)
                    clip = _resample_if_needed(clip, sr, SAMPLE_RATE)
                    turn_clips.append(clip)
                    providers_seen.append(str(meta.get("provider_used") or active_provider))
                    loaded_cached = True
            except Exception:
                loaded_cached = False

        if not loaded_cached:
            clip, used_prov = _synthesize_turn_waveform(
                text,
                speaker=speaker,
                voice=voice,
                speed=speed,
                provider=active_provider,
            )
            _write_wav_float32(wav_file, clip, SAMPLE_RATE)
            _atomic_write_json(
                meta_file,
                {
                    "turn_id": turn_id,
                    "cache_key": cache_key,
                    "provider_used": used_prov,
                    "voice": voice,
                    "speed": speed,
                },
            )
            turn_clips.append(clip)
            providers_seen.append(used_prov)
            # If primary backend failed over mid-run, keep using the working fallback
            if used_prov != active_provider:
                active_provider = used_prov

        pct = 10 + int(65 * (idx + 1) / max(1, len(raw_turns)))
        _emit_progress(pct, f"Synthesized turn {idx + 1}/{len(raw_turns)} ({turn_id})")

    # 2. Trim dead air (-45dB, 25ms tail) & RMS match each turn
    processed_clips: list[np.ndarray] = [
        _match_rms(_trim_dead_air(clip), target_rms=TARGET_RMS) for clip in turn_clips
    ]

    # 3. Sample-Exact NumPy Stitcher (0.00ms cumulative drift)
    _emit_progress(78, "Stitching sample-exact timeline with dynamic turn pacing...")

    placements: list[tuple[int, int]] = []  # (start_sample, end_sample) per turn
    cursor = 0
    for idx, (turn, clip) in enumerate(zip(raw_turns, processed_clips)):
        if idx > 0:
            prev_turn = raw_turns[idx - 1]
            prev_clip = processed_clips[idx - 1]
            prev_slot = str(prev_turn.get("visual_slot_id") or "")
            curr_slot = str(turn.get("visual_slot_id") or "")

            if curr_slot != prev_slot:
                gap_ms = GAP_VISUAL_CHANGE_MS
            elif (
                _should_micro_overlap(turn, prev_turn)
                and len(prev_clip) > int(0.40 * SAMPLE_RATE)
                and len(clip) > int(0.30 * SAMPLE_RATE)
            ):
                gap_ms = GAP_MICRO_OVERLAP_MS
            else:
                gap_ms = GAP_NORMAL_MS

            gap_samples = int(round(gap_ms * SAMPLE_RATE / 1000.0))
            cursor = max(placements[-1][0] + int(0.15 * SAMPLE_RATE), cursor + gap_samples)

        start_sample = cursor
        end_sample = start_sample + len(clip)
        placements.append((start_sample, end_sample))
        cursor = end_sample

    tail_samples = int(round(EPISODE_TAIL_MS * SAMPLE_RATE / 1000.0))
    total_samples = max(1, cursor + tail_samples)

    timeline = np.zeros(total_samples, dtype=np.float32)

    for idx, ((start_s, end_s), clip) in enumerate(zip(placements, processed_clips)):
        seg = clip.copy()
        # Clean crossfade if overlapping previous turn
        if idx > 0:
            prev_end = placements[idx - 1][1]
            overlap_n = prev_end - start_s
            if overlap_n > 0:
                ov = min(overlap_n, len(seg), prev_end)
                if ov > 1:
                    t_ramp = np.linspace(0.0, 0.5 * math.pi, ov, dtype=np.float32)
                    fade_out = np.cos(t_ramp)
                    fade_in = np.sin(t_ramp)
                    timeline[start_s : start_s + ov] *= fade_out
                    seg[:ov] *= fade_in
        timeline[start_s:end_s] += seg

    # Add ultra-subtle -54dB pink room tone
    room_tone = _generate_pink_room_tone(total_samples, rms_target=ROOM_TONE_RMS)
    timeline = np.clip(timeline + room_tone, -0.98, 0.98).astype(np.float32)

    # Write stitched 24kHz WAV
    _write_wav_float32(stitched_wav_path, timeline, SAMPLE_RATE)

    # 4. Broadcast mastering via FFmpeg loudnorm -> CBR 192k MP3
    _emit_progress(86, "Mastering broadcast MP3 (EBU R128 -16 LUFS, CBR 192k)...")
    _master_to_mp3(stitched_wav_path, mp3_path)

    # 5. Build exact per-turn timing records
    turns_out: list[dict[str, Any]] = []
    for idx, (turn, (start_s, end_s)) in enumerate(zip(raw_turns, placements)):
        start_ms = int(round(start_s * 1000.0 / SAMPLE_RATE))
        end_ms = int(round(end_s * 1000.0 / SAMPLE_RATE))
        merged = dict(turn)
        merged["turn_idx"] = int(turn.get("turn_idx", idx))
        merged["turn_id"] = str(turn.get("turn_id") or f"T{idx + 1:02d}")
        merged["start_ms"] = start_ms
        merged["end_ms"] = end_ms
        merged["duration_ms"] = max(1, end_ms - start_ms)
        turns_out.append(merged)

    total_duration_ms = int(round(total_samples * 1000.0 / SAMPLE_RATE))
    mp3_dur_ms = _probe_audio_duration_ms(mp3_path)

    # 6. Compute 200-bucket normalized waveform peaks & WebVTT
    _emit_progress(94, "Writing WebVTT subtitles & waveform peaks...")
    waveform_peaks = compute_waveform_peaks(timeline, num_buckets=200)
    write_webvtt(turns_out, vtt_path)

    provider_used = providers_seen[-1] if providers_seen else active_provider
    # Prefer reporting primary Kokoro if majority of turns used it
    if providers_seen:
        counts: dict[str, int] = {}
        for p in providers_seen:
            counts[p] = counts.get(p, 0) + 1
        provider_used = max(counts.items(), key=lambda kv: kv[1])[0]

    result: dict[str, Any] = {
        "schema_version": 1,
        "episode_hash": episode_hash,
        "video_title": turns_doc.get("video_title", ""),
        "hosts": turns_doc.get(
            "hosts",
            {
                "A": {"name": "Maya", "role": "enthusiastic"},
                "B": {"name": "Liam", "role": "analytical"},
            },
        ),
        "provider_used": provider_used,
        "voices": voices_map,
        "sample_rate": SAMPLE_RATE,
        "total_duration_ms": total_duration_ms,
        "mp3_duration_ms": mp3_dur_ms if mp3_dur_ms is not None else total_duration_ms,
        "mp3_path": str(mp3_path),
        "vtt_path": str(vtt_path),
        "stitched_wav_path": str(stitched_wav_path),
        "waveform_peaks": waveform_peaks,
        "turns": turns_out,
    }

    _atomic_write_json(timings_json_path, result)
    _emit_progress(100, f"Podcast audio mastered ({total_duration_ms / 1000.0:.1f}s via {provider_used}).")
    return result
