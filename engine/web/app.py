"""FastAPI dashboard: queue, live progress + ETA, review gate, previews."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from ..brand import BRANDKIT_DIR
from ..config import ENGINE_ROOT, active_config_path
from ..runner import approve_plan
from ..state import ALL_TAGS, folder_tag, project_base_name

log = logging.getLogger("vee.web")

UI_FILE = Path(__file__).parent / "ui" / "index.html"


def create_app(state) -> FastAPI:
    app = FastAPI(title="vee dashboard")

    def find_project(name: str) -> Path:
        for p in state.cfg.projects_dir.iterdir():
            if p.is_dir() and project_base_name(p) == name:
                return p
        raise HTTPException(404, f"project {name} not found")

    # ------------------------------------------------------------ pages
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return UI_FILE.read_text()

    @app.get("/how", response_class=HTMLResponse)
    def how_it_works() -> str:
        return (ENGINE_ROOT / "docs" / "how-it-works.html").read_text()

    # ------------------------------------------------------------ status
    @app.get("/api/status")
    def status() -> dict:
        projects = []
        if state.cfg.projects_dir.exists():
            for p in sorted(state.cfg.projects_dir.iterdir()):
                if not p.is_dir() or folder_tag(p) is None:
                    continue
                base = project_base_name(p)
                entry = {"name": base, "tag": folder_tag(p),
                         "folder": p.name, "progress": None}
                prog = p / "work" / "progress.json"
                if prog.exists():
                    try:
                        entry["progress"] = json.loads(prog.read_text())
                    except json.JSONDecodeError:
                        pass
                outputs = p / "output"
                entry["outputs"] = sorted(
                    f.name for f in outputs.glob("*")) if outputs.exists() else []
                shorts = outputs / "shorts"
                if shorts.exists():
                    entry["shorts"] = sorted(f.name for f in shorts.glob("*.mp4"))
                projects.append(entry)
        return {
            "current": state.current,
            "last_event": state.last_event.to_dict() if state.last_event else None,
            "history": state.history,
            "projects": projects,
        }

    @app.get("/api/events")
    async def events() -> EventSourceResponse:
        q = state.subscribe()

        async def gen():
            try:
                while True:
                    try:
                        payload = q.get_nowait()
                    except Exception:
                        await asyncio.sleep(0.3)
                        continue
                    yield {"event": "update", "data": json.dumps(payload)}
            finally:
                state.unsubscribe(q)

        return EventSourceResponse(gen())

    # ------------------------------------------------------------ project detail
    @app.get("/api/project/{name}")
    def project_detail(name: str) -> dict:
        p = find_project(name)
        detail = {"name": name, "tag": folder_tag(p), "folder": p.name}
        for key, rel in [("state", "work/state.json"),
                         ("progress", "work/progress.json"),
                         ("direction", "work/direction.json"),
                         ("qc", "work/qc_report.json")]:
            f = p / rel
            if f.exists():
                try:
                    detail[key] = json.loads(f.read_text())
                except json.JSONDecodeError:
                    pass
        shorts = p / "output" / "shorts"
        if shorts.exists():
            detail["shorts"] = sorted(f.name for f in shorts.glob("*.mp4"))
        for key, rel in [("edit_plan", "output/edit_plan.md"),
                         ("transcript_md", "output/edited_transcribed_video.md"),
                         ("metadata_md", "output/metadata.md"),
                         ("error", "output/error_report.md"),
                         ("log_tail", "work/pipeline.log")]:
            f = p / rel
            if f.exists():
                text = f.read_text()
                detail[key] = text[-8000:] if key == "log_tail" else text
        return detail

    @app.post("/api/project/{name}/approve")
    def approve(name: str) -> dict:
        p = find_project(name)
        approve_plan(p)
        return {"ok": True, "note": "approved — the daemon will resume it shortly"}

    @app.post("/api/project/{name}/direction")
    async def save_direction(name: str, body: dict) -> dict:
        from ..models import Direction
        p = find_project(name)
        d = Direction.model_validate(body)  # reject invalid edits
        (p / "work" / "direction.json").write_text(d.model_dump_json(indent=2))
        return {"ok": True}

    # ------------------------------------------------------------ files
    @app.get("/api/project/{name}/file")
    def project_file(name: str, path: str) -> FileResponse:
        p = find_project(name)
        target = (p / path).resolve()
        if not str(target).startswith(str(p.resolve())) or not target.is_file():
            raise HTTPException(404)
        return FileResponse(target)

    # ------------------------------------------------------------ brand & config
    @app.get("/api/brand")
    def get_brand() -> JSONResponse:
        f = BRANDKIT_DIR / "brand.yaml"
        return JSONResponse({"yaml": f.read_text() if f.exists() else ""})

    @app.post("/api/brand")
    async def set_brand(body: dict) -> dict:
        text = body.get("yaml", "")
        yaml.safe_load(text)  # validate before write
        (BRANDKIT_DIR / "brand.yaml").write_text(text)
        from .. import brand as brand_mod
        brand_mod.load_brand.cache_clear()
        return {"ok": True}

    @app.get("/api/config")
    def get_config_text() -> JSONResponse:
        f = active_config_path()
        return JSONResponse({"yaml": f.read_text() if f.exists() else ""})

    @app.post("/api/config")
    async def set_config_text(body: dict) -> dict:
        from ..config import Config
        text = body.get("yaml", "")
        data = yaml.safe_load(text) or {}
        Config.model_validate(data)  # must parse AND validate
        f = active_config_path()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        return {"ok": True, "note": "restart the daemon to apply"}

    return app
