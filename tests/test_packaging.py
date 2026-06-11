import json
from pathlib import Path

from engine.config import Config, active_config_path


ROOT = Path(__file__).resolve().parents[1]


def test_npm_manifest_exposes_global_vee_without_pycache_glob():
    pkg = json.loads((ROOT / "package.json").read_text())

    assert pkg["name"] == "@vindepemarte/vee"
    assert pkg["version"] == "0.1.0"
    assert pkg["bin"]["vee"] == "./npm/bin/vee.js"
    assert "engine/**" not in pkg["files"]
    assert "engine/**/*.py" in pkg["files"]
    assert "npm/bin/vee.js" in pkg["files"]


def test_npm_launcher_updates_and_uses_user_config():
    script = (ROOT / "npm" / "bin" / "vee.js").read_text()

    assert '"view", "@vindepemarte/vee", "version"' in script
    assert "Update @vindepemarte/vee" in script
    assert '"install", "-g", "@vindepemarte/vee@latest"' in script
    assert "VEE_CONFIG: CONFIG_PATH" in script
    assert "VEE_BRANDKIT_DIR: BRANDKIT_DIR" in script
    assert "VEE_STATE_DIR: APP_HOME" in script


def test_config_load_uses_vee_config_env(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("projects_dir: ./incoming\n")
    monkeypatch.setenv("VEE_CONFIG", str(cfg_file))

    cfg = Config.load()

    assert active_config_path() == cfg_file
    assert cfg.config_path == cfg_file
    assert cfg.projects_dir == (tmp_path / "incoming").resolve()
