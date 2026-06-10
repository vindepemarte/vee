"""`vee doctor` — environment validation."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from rich.console import Console

from .config import get_config


def run_doctor(console: Console) -> int:
    cfg = get_config()
    failures = 0

    def check(name: str, ok: bool, hint: str = "") -> None:
        nonlocal failures
        mark = "[green]✓[/]" if ok else "[red]✗[/]"
        console.print(f" {mark} {name}" + (f" — [dim]{hint}[/]" if not ok and hint else ""))
        if not ok:
            failures += 1

    console.print("[bold]vee doctor[/]\n")

    check("ffmpeg", shutil.which("ffmpeg") is not None, "brew install ffmpeg")
    check("ffprobe", shutil.which("ffprobe") is not None, "brew install ffmpeg")

    # ollama + model
    try:
        from .llm.client import OllamaClient
        client = OllamaClient(cfg.ollama)
        up = client.is_available()
        check("ollama server", up, f"start ollama, expected at {cfg.ollama.base_url}")
        if up:
            import httpx
            tags = httpx.get(f"{cfg.ollama.base_url}/api/tags", timeout=10).json()
            names = [m["name"] for m in tags.get("models", [])]
            has = any(n.startswith(cfg.ollama.model) for n in names)
            check(f"model {cfg.ollama.model}", has,
                  f"ollama pull {cfg.ollama.model}")
    except Exception as e:
        check("ollama server", False, str(e)[:120])

    # python deps
    for mod, hint in [("whisperx", "uv sync --extra asr"),
                      ("scenedetect", "uv sync"),
                      ("pysubs2", "uv sync"),
                      ("rapidfuzz", "uv sync")]:
        try:
            __import__(mod)
            check(f"python: {mod}", True)
        except ImportError:
            check(f"python: {mod}", False, hint)

    df = shutil.which("deepFilter") or (Path(sys.executable).parent / "deepFilter").exists()
    check("deepFilterNet (optional)", bool(df), "uv sync --extra enhance")

    # videotoolbox encoder
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True, timeout=15)
        check("h264_videotoolbox", "h264_videotoolbox" in out.stdout,
              "hardware encoder missing — set render.encoder: libx264")
    except Exception:
        check("h264_videotoolbox", False)

    check("projects dir", cfg.projects_dir.exists(),
          f"mkdir -p {cfg.projects_dir}")

    console.print()
    if failures:
        console.print(f"[red]{failures} problem(s) found[/]")
    else:
        console.print("[green]all good — drop a folder in "
                      f"{cfg.projects_dir} ending in _undone[/]")
    return 1 if failures else 0
