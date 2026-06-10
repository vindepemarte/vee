"""Render brand-kit HTML templates to video assets.

Primary backend: HyperFrames CLI (deterministic headless-Chrome rendering;
overlays come out as MOV with alpha). Fallback backend: pure ffmpeg
(drawtext on brand colors) so the pipeline never hard-fails on a missing
node/Chrome — quality degrades, the pipeline survives.
"""
from __future__ import annotations

import html
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..brand import load_brand, template_dir
from ..media import MediaError, run_ffmpeg

log = logging.getLogger("vee.hf")

HF_TIMEOUT_S = 600


class AssetRenderError(RuntimeError):
    pass


def resolve_logo(brand: dict) -> Path | None:
    """Find the brand logo: absolute path, brandkit/, or project root."""
    raw = brand.get("logo")
    if not raw:
        return None
    from ..config import ENGINE_ROOT
    name = Path(str(raw)).name
    for cand in (Path(str(raw)).expanduser(),
                 Path(__file__).resolve().parents[2] / "brandkit" / name,
                 ENGINE_ROOT / name):
        if cand.is_file():
            return cand
    log.warning("brand logo %r not found — cards render without it", raw)
    return None


def _subs(brand: dict, content: dict[str, str], duration: float) -> dict[str, str]:
    c = brand["colors"]
    logo = resolve_logo(brand)
    logo_tag = (f'<img class="logo" src="logo{logo.suffix}" alt="" />'
                if logo else "")
    bullets = [
        f"<li>{html.escape(line.strip())}</li>"
        for line in content.get("bullets", "").splitlines()
        if line.strip()
    ]
    return {
        "{{LOGO_TAG}}": logo_tag,
        "{{BG}}": c["background"], "{{SURFACE}}": c["surface"],
        "{{PRIMARY}}": c["primary"], "{{ACCENT}}": c["accent"],
        "{{TEXT}}": c["text"], "{{MUTED}}": c["muted"],
        "{{FONT_HEADING}}": brand["fonts"]["heading"],
        "{{CHANNEL}}": html.escape(brand.get("name", "")),
        "{{DURATION}}": f"{duration:.2f}",
        "{{TITLE}}": html.escape(content.get("title", "")),
        "{{SUBTITLE}}": html.escape(content.get("subtitle", "")),
        "{{TEXT_CONTENT}}": html.escape(content.get("text", "")),
        "{{BULLETS_HTML}}": "\n".join(bullets),
        "{{KICKER}}": html.escape(content.get("kicker", "Chapter")),
    }


def render_template(template: str, content: dict[str, str], duration: float,
                    out: Path, *, alpha: bool = False) -> Path:
    """Render `template` (e.g. 'title-card') with `content` to `out`."""
    brand = load_brand()
    src = template_dir() / f"{template}.html"
    if not src.exists():
        raise AssetRenderError(f"unknown template: {template}")

    html_text = src.read_text()
    for k, v in _subs(brand, content, duration).items():
        html_text = html_text.replace(k, v)

    if _hyperframes_available():
        try:
            return _render_hyperframes(html_text, duration, out, alpha=alpha)
        except Exception as e:
            log.warning("hyperframes render failed (%s) — using ffmpeg fallback", e)
    return _render_fallback(template, content, duration, out, alpha=alpha)


# ------------------------------------------------------------------ backends

def _hyperframes_available() -> bool:
    return shutil.which("npx") is not None


def _render_hyperframes(html_text: str, duration: float, out: Path, *,
                        alpha: bool) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vee_hf_") as td:
        proj = Path(td)
        (proj / "index.html").write_text(html_text)
        shutil.copytree(template_dir() / "vendor", proj / "vendor")
        logo = resolve_logo(load_brand())
        if logo:
            shutil.copy(logo, proj / f"logo{logo.suffix}")
        target = out.with_suffix(".mov") if alpha else out.with_suffix(".mp4")
        cmd = ["npx", "--yes", "hyperframes", "render", str(proj),
               "-o", str(target), "--fps", "30", "--quality", "standard",
               "--quiet"]
        if alpha:
            cmd += ["--format", "mov"]
        res = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=HF_TIMEOUT_S)
        if res.returncode != 0 or not target.exists():
            raise AssetRenderError(
                f"hyperframes render failed: {res.stderr[-500:]}")
        return target


def _render_fallback(template: str, content: dict[str, str], duration: float,
                     out: Path, *, alpha: bool) -> Path:
    """ffmpeg drawtext fallback — plain but reliable."""
    brand = load_brand()
    c = brand["colors"]
    out.parent.mkdir(parents=True, exist_ok=True)

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace(":", r"\:").replace("'", r"\'")

    font = "/System/Library/Fonts/Helvetica.ttc"
    title = esc(content.get("title", content.get("text", "")))
    subtitle = esc(content.get("subtitle", ""))

    if alpha:
        target = out.with_suffix(".mov")
        text = esc(content.get("text", ""))
        vf = (f"drawbox=x=ih*0.06:y=ih*0.08:w=iw*0.42:h=120:"
              f"color={c['surface']}E0:t=fill,"
              f"drawtext=fontfile={font}:text='{text}':x=w*0.08:y=h*0.08+38:"
              f"fontsize=40:fontcolor={c['text']},"
              f"fade=t=in:st=0:d=0.4:alpha=1,"
              f"fade=t=out:st={duration - 0.4:.2f}:d=0.4:alpha=1")
        run_ffmpeg(["-f", "lavfi",
                    "-i", f"color=c=black@0.0:s=1920x1080:r=30,format=rgba",
                    "-vf", vf, "-t", f"{duration:.2f}",
                    "-c:v", "qtrle", str(target)])
        return target

    target = out.with_suffix(".mp4")
    lines = [
        f"drawtext=fontfile={font}:text='{title}':x=(w-tw)/2:y=(h-th)/2-60:"
        f"fontsize=96:fontcolor={c['text']}",
    ]
    if subtitle:
        lines.append(
            f"drawtext=fontfile={font}:text='{subtitle}':x=(w-tw)/2:y=(h)/2+70:"
            f"fontsize=44:fontcolor={c['muted']}")
    vf = ",".join(lines + [
        "fade=t=in:st=0:d=0.4",
        f"fade=t=out:st={duration - 0.4:.2f}:d=0.4",
    ])
    run_ffmpeg(["-f", "lavfi", "-i",
                f"color=c={c['background']}:s=1920x1080:r=30",
                "-vf", vf, "-t", f"{duration:.2f}",
                "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                str(target)])
    return target
