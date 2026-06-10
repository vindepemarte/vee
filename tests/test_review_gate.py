from pathlib import Path

from engine.config import Config
from engine.daemon import DaemonState, Watcher
from engine.runner import RunOutcome, run_project
from engine.state import ProjectPaths, ProjectState, save_state


def _project(root: Path, direct_done: bool = False) -> Path:
    project = root / "sample_review"
    project.mkdir()
    paths = ProjectPaths(project)
    state = ProjectState(project_name="sample")
    if direct_done:
        state.stages["direct"].status = "done"
    save_state(paths, state)
    return project


def test_review_tag_is_candidate_before_direct_stage(tmp_path):
    project = _project(tmp_path, direct_done=False)
    cfg = Config(projects_dir=tmp_path)
    watcher = Watcher(DaemonState(cfg=cfg))

    assert project in watcher._candidates()


def test_review_tag_waits_after_direct_until_approved(tmp_path):
    project = _project(tmp_path, direct_done=True)
    cfg = Config(projects_dir=tmp_path)
    watcher = Watcher(DaemonState(cfg=cfg))

    assert project not in watcher._candidates()
    result = run_project(project, cfg)
    assert result.outcome == RunOutcome.PAUSED_FOR_REVIEW

    (project / "work" / "plan_approved").touch()
    assert project in watcher._candidates()
