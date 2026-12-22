from __future__ import annotations

import pytest


def test_espeak_durations():
    pytest.importorskip("espeakng_loader")
    from chotu_tts.cli.espeak_durations import phonemize_with_durations, shutdown

    try:
        segs = phonemize_with_durations("hello world", "en-us")
    except (OSError, RuntimeError) as exc:  # espeak library not available here
        pytest.skip(f"espeak-ng unavailable: {exc}")
    finally:
        shutdown()

    assert segs
    assert all(s["phoneme"] for s in segs)
    assert all(s["dur_ms"] >= 0 for s in segs)
    assert all(s["end_ms"] >= s["start_ms"] for s in segs)
    assert sum(s["dur_ms"] for s in segs) > 0
