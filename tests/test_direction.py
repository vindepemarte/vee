from pathlib import Path
from types import SimpleNamespace

from engine.config import Config
from engine.models import EDL, KeepSegment
from engine.pipeline.s06_direct import (LLMCard, LLMDirection, LLMLayout,
                                        LLMSlide, _sanitize)


def _ctx(edl: EDL):
    return SimpleNamespace(edl=edl, cfg=Config(projects_dir=Path(".")))


def test_sanitize_accepts_slides_and_guarantees_fullscreen_sfx():
    edl = EDL(
        keeps=[KeepSegment(id=0, start=0, end=40)],
        source_duration_s=40,
        edited_duration_s=40,
    )
    raw = LLMDirection(
        layouts=[LLMLayout(start_s=0, end_s=40, layout="screen-only")],
        title_card=LLMCard(t_s=0, title="Opening"),
        slides=[LLMSlide(t_s=12, title="Key steps",
                         bullets=["Install deps", "Run the daemon"])],
    )

    direction = _sanitize(_ctx(edl), raw, edited_dur=40, has_camera=False)

    slide = next(i for i in direction.insertions if i.kind == "slide")
    assert slide.template == "slide"
    assert slide.mode == "fullscreen"
    assert slide.content["bullets"] == "Install deps\nRun the daemon"
    assert {(cue.name, round(cue.t, 1), cue.gain_db) for cue in direction.sfx} >= {
        ("whoosh", 0.0, -10.0),
        ("whoosh", 12.0, -10.0),
    }


def test_llm_models_accept_common_field_name_drift():
    raw = LLMDirection.model_validate({
        "layouts": [{"start": 0.0, "end": 40.0, "layout": "screen-only"}],
        "chapters": [{"t": 5.0, "title": "Setup"}],
        "shorts": [{"start": 0.0, "end": 35.0}],
        "callouts": [{"t_s": 8.0, "duration": 3.0, "text": "npm i -g vee"}],
    })

    assert raw.layouts[0].end_s == 40.0
    assert raw.chapters[0].t_s == 5.0
    assert raw.shorts[0].hook == ""
    assert raw.callouts[0].duration_s == 3.0


def test_llm_schema_still_advertises_canonical_names():
    schema = LLMDirection.model_json_schema()
    layout = schema["$defs"]["LLMLayout"]["properties"]

    assert "start_s" in layout and "end_s" in layout


def test_sanitize_synthesizes_short_from_longest_keep_run():
    edl = EDL(
        keeps=[
            KeepSegment(id=0, start=0, end=10),
            KeepSegment(id=1, start=20, end=60),
        ],
        source_duration_s=60,
        edited_duration_s=50,
    )
    raw = LLMDirection(
        layouts=[LLMLayout(start_s=0, end_s=50, layout="screen-only")],
        title="Fallback hook",
        shorts=[],
    )

    direction = _sanitize(_ctx(edl), raw, edited_dur=50, has_camera=False)

    assert len(direction.shorts) == 1
    assert direction.shorts[0].start == 20
    assert direction.shorts[0].end == 60
    assert direction.shorts[0].hook == "Fallback hook"
