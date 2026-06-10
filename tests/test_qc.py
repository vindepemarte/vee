from pathlib import Path

from engine.pipeline import s10_qc


def test_stream_durations_read_duration_and_timebase(monkeypatch):
    monkeypatch.setattr(s10_qc, "ffprobe_json", lambda _p: {
        "streams": [
            {"codec_type": "video", "duration": "10.000000"},
            {"codec_type": "audio", "duration_ts": 480960,
             "time_base": "1/48000"},
        ]
    })

    assert s10_qc._stream_durations(Path("final.mp4")) == (10.0, 10.02)


def test_stream_duration_check_flags_av_drift(monkeypatch):
    monkeypatch.setattr(s10_qc, "_stream_durations",
                        lambda _p: (10.0, 10.3))

    issues = s10_qc._stream_duration_check(Path("final.mp4"), 10.0)

    assert any(i.code == "av-duration-mismatch" for i in issues)


def test_stream_duration_check_flags_plan_drift(monkeypatch):
    monkeypatch.setattr(s10_qc, "_stream_durations",
                        lambda _p: (10.9, 10.9))

    issues = s10_qc._stream_duration_check(Path("final.mp4"), 10.0)

    assert {i.code for i in issues} >= {
        "video-duration-mismatch",
        "audio-duration-mismatch",
    }
