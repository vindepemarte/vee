"""Timeline mapping and layout splitting."""
from pathlib import Path

from engine.models import (EDL, Direction, KeepSegment, LayoutSpan, MediaInfo,
                           MediaRole, ProjectInputs, SyncOffsets)
from engine.render.timeline import build_plan, edited_to_master, master_to_edited


def _edl() -> EDL:
    return EDL(keeps=[KeepSegment(id=0, start=0, end=2),
                      KeepSegment(id=1, start=6, end=10)],
               source_duration_s=10, edited_duration_s=6)


def _inputs(camera: bool = True) -> ProjectInputs:
    screen = MediaInfo(path=Path("s.mp4"), role=MediaRole.SCREEN,
                       duration_s=10, width=1920, height=1080, fps=30,
                       has_audio=True)
    cam = MediaInfo(path=Path("c.mp4"), role=MediaRole.CAMERA,
                    duration_s=12, width=1280, height=720, fps=30,
                    has_audio=True) if camera else None
    return ProjectInputs(screen=screen, camera=cam,
                         sync=SyncOffsets(master=MediaRole.SCREEN,
                                          camera_s=1.7 if camera else None))


def test_master_edited_roundtrip():
    edl = _edl()
    assert master_to_edited(1.0, edl) == 1.0
    assert master_to_edited(7.0, edl) == 3.0
    assert master_to_edited(4.0, edl) is None          # inside a cut
    assert edited_to_master(3.0, edl) == 7.0


def test_plan_splits_on_layout_boundary():
    direction = Direction(layouts=[
        LayoutSpan(start=0, end=8, layout="camera-pip"),
        LayoutSpan(start=8, end=10, layout="camera-full"),
    ])
    plan = build_plan(_inputs(), _edl(), direction, 1920, 1080, None)
    # keep #2 (6→10) must be split at master t=8
    spans = [(s.master_start, s.master_end, s.layout) for s in plan.segments]
    assert (6, 8, "camera-pip") in spans and (8, 10, "camera-full") in spans
    assert abs(plan.edited_duration - 6.0) < 1e-6
    assert plan.camera_offset == 1.7


def test_no_camera_degrades_layouts():
    direction = Direction(layouts=[
        LayoutSpan(start=0, end=10, layout="camera-full")])
    plan = build_plan(_inputs(camera=False), _edl(), direction, 1920, 1080, None)
    assert all(s.layout == "screen-only" for s in plan.segments)


def test_edited_start_is_contiguous():
    plan = build_plan(_inputs(), _edl(), None, 1920, 1080, 30.0)
    cursor = 0.0
    for seg in plan.segments:
        assert abs(seg.edited_start - cursor) < 1e-6
        cursor += seg.duration
