"""Per-phoneme durations from eSpeak NG via its phoneme-event callback.

eSpeak emits an ``espeakEVENT_PHONEME`` event (with the phoneme name and its
start time in ms) for every phoneme it synthesizes. This module drives the
espeak-ng shared library through ctypes, collects those events and turns the
start times into durations - useful as duration targets or as a sanity check
for the v0.4 duration head.

Usage::

    from chotu_tts.cli.espeak_durations import phonemize_with_durations
    segs = phonemize_with_durations("hello world", "en-us")
    # [{"phoneme": "h", "start_ms": 0, "end_ms": 60, "dur_ms": 60, "dur_frames": 4}, ...]
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import numpy as np

_LOCK = threading.Lock()
_STATE: dict = {}


class _EventId(ctypes.Union):
    _fields_ = [
        ("number", ctypes.c_int),
        ("name", ctypes.c_char_p),
        ("string", ctypes.c_char * 8),
    ]


class _Event(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("unique_identifier", ctypes.c_uint),
        ("text_position", ctypes.c_int),
        ("length", ctypes.c_int),
        ("audio_position", ctypes.c_int),
        ("sample", ctypes.c_int),
        ("user_data", ctypes.c_void_p),
        ("id", _EventId),
    ]


_EVENT_WORD = 1
_EVENT_PHONEME = 7
_EVENT_MSG_TERMINATED = 6
_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.POINTER(_Event)
)


def _load():
    if "lib" in _STATE:
        return _STATE
    import espeakng_loader

    lib = ctypes.CDLL(str(espeakng_loader.get_library_path()))
    lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.espeak_Initialize.restype = ctypes.c_int
    lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    lib.espeak_SetVoiceByName.restype = ctypes.c_int
    lib.espeak_SetSynthCallback.argtypes = [_CALLBACK]
    lib.espeak_Synth.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint),
        ctypes.c_void_p,
    ]
    lib.espeak_Synth.restype = ctypes.c_int
    lib.espeak_Synchronize.restype = ctypes.c_int
    lib.espeak_Terminate.restype = ctypes.c_int
    lib.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.espeak_SetParameter.restype = ctypes.c_int

    data_path = Path(str(espeakng_loader.get_data_path()))
    # espeak_Initialize wants the directory that *contains* espeak-ng-data.
    rate = lib.espeak_Initialize(1, 0, str(data_path.parent).encode(), 0x0001 | 0x0002)
    if rate <= 0:
        raise RuntimeError("failed to initialize espeak-ng")
    _STATE.update(lib=lib, sample_rate=int(rate))
    return _STATE


def set_parameters(rate: int | None = None, pitch: int | None = None) -> None:
    """Set eSpeak speaking rate (wpm) and/or base pitch (0-100, 50=normal)."""
    st = _load()
    with _LOCK:
        if rate is not None:
            st["lib"].espeak_SetParameter(1, int(rate), 0)  # espeakRATE
        if pitch is not None:
            st["lib"].espeak_SetParameter(3, int(pitch), 0)  # espeakPITCH


def _segments(events: list[tuple[str, int]], end_ms: int) -> list[dict]:
    if not events:
        return []
    # Trim leading/trailing empty-name events (end-of-clause markers).
    first = next((i for i, (name, _) in enumerate(events) if name), None)
    if first is None:
        return []
    last = max(i for i, (name, _) in enumerate(events) if name)

    segs: list[dict] = []
    i = first
    while i <= last:
        name, start = events[i]
        if name:
            end = events[i + 1][1] if i + 1 < len(events) else max(end_ms, start)
            i += 1
        else:
            # Coalesce consecutive interior empty-name events (word boundaries /
            # pauses) into a single space token matching data/vocab_v04.json.
            j = i
            while j <= last and not events[j][0]:
                j += 1
            name = " "
            end = events[j][1] if j < len(events) else max(end_ms, start)
            i = j
        dur = max(0, end - start)
        # Round boundaries, not durations, so per-phoneme frames telescope to
        # the total instead of accumulating up to half a frame of error each.
        start_f = int(round(start * 80 / 1000))
        end_f = int(round(end * 80 / 1000))
        segs.append(
            {
                "phoneme": name,
                "start_ms": start,
                "end_ms": end,
                "dur_ms": dur,
                "dur_frames": max(0, end_f - start_f),
            }
        )
    return segs


def _synth(text: str, language: str):
    st = _load()
    lib = st["lib"]
    events: list[tuple[str, int]] = []
    end_ms = [0]
    pcm = bytearray()

    def on_audio(wav, numsamples, ev):
        if numsamples and bool(wav):
            pcm.extend(ctypes.string_at(wav, numsamples * 2))
        i = 0
        while ev[i].type != 0:
            e = ev[i]
            if e.type == _EVENT_PHONEME:
                raw = bytes(e.id.string).split(b"\x00", 1)[0]
                events.append((raw.decode("utf-8", "replace"), int(e.audio_position)))
            elif e.type == _EVENT_WORD:
                # Emit an empty-name boundary marker; _segments() trims leading/
                # trailing markers and coalesces interior ones into a single " ".
                events.append(("", int(e.audio_position)))
            elif e.type == _EVENT_MSG_TERMINATED:
                end_ms[0] = int(e.audio_position)
            i += 1
        return 0

    cb = _CALLBACK(on_audio)
    lib.espeak_SetVoiceByName(language.encode())
    lib.espeak_SetSynthCallback(cb)
    payload = text.encode("utf-8")
    status = lib.espeak_Synth(payload, len(payload), 0, 1, 0, 1, None, None)
    if status != 0:
        raise RuntimeError(f"espeak_Synth failed with status {status}")
    lib.espeak_Synchronize()
    return events, end_ms[0], bytes(pcm)


def phonemize_with_durations(text: str, language: str = "en-us") -> list[dict]:
    """Return per-phoneme segments with ms and 80 Hz frame durations.

    ``espeak_EVENT_PHONEME`` marks phoneme starts, so each duration is the gap
    to the next event; the last one runs to the end of the message.
    """
    with _LOCK:
        events, end_ms, _ = _synth(text, language)
    return _segments(events, end_ms)


def synthesize_with_durations(text: str, language: str = "en-us") -> tuple[np.ndarray, int, list[dict]]:
    """Return ``(audio float32 mono, sample_rate, per-phoneme segments)``."""
    with _LOCK:
        events, end_ms, pcm = _synth(text, language)
        sample_rate = int(_STATE["sample_rate"])
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sample_rate, _segments(events, end_ms)


def phoneme_sequence(text: str, language: str = "en-us") -> list[str]:
    """Return the eSpeak phoneme sequence (one name per phoneme, no durations)."""
    with _LOCK:
        events, end_ms, _ = _synth(text, language)
    return [s["phoneme"] for s in _segments(events, end_ms)]


def shutdown() -> None:
    with _LOCK:
        if "lib" in _STATE:
            _STATE["lib"].espeak_Terminate()
            _STATE.clear()
