from pathlib import Path


UI = Path("engine/web/ui/index.html")


def test_dashboard_refresh_does_not_rerender_playing_video():
    html = UI.read_text()

    assert "function detailVideoIsPlaying()" in html
    assert "if (selected && !detailVideoIsPlaying())" in html


def test_history_entries_open_project_detail():
    html = UI.read_text()

    assert 'class="hist" onclick="openProject' in html
