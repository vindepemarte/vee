"""`vee` — command line interface."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (BarColumn, Progress, SpinnerColumn, TextColumn,
                           TimeRemainingColumn)

from .config import Config
from .progress import ProgressEvent, ProgressReporter
from .runner import RunOutcome, approve_plan, compute_skips, run_project
from .state import project_base_name

app = typer.Typer(help="Video Editing Engine — local AI video production suite",
                  no_args_is_help=True)
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False,
                              rich_tracebacks=True)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _run_with_progress(root: Path, cfg: Config):
    name = project_base_name(root)
    reporter = ProgressReporter(name, skipped=compute_skips(cfg))

    bar = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.fields[stage_label]}"),
        BarColumn(bar_width=40),
        TextColumn("{task.percentage:>5.1f}%"),
        TimeRemainingColumn(),
        TextColumn("[dim]{task.fields[message]}"),
        console=console,
    )
    with bar:
        task = bar.add_task("pipeline", total=1000, stage_label="Starting…",
                            message="")

        def on_event(ev: ProgressEvent) -> None:
            bar.update(task, completed=int(ev.overall_frac * 1000),
                       stage_label=ev.stage_label, message=ev.message[:48])

        reporter.subscribe(on_event)
        result = run_project(root, cfg, reporter)

    if result.outcome == RunOutcome.DONE:
        console.print(f"\n[bold green]✓ Done[/] → {result.root / 'output'}")
    elif result.outcome == RunOutcome.PAUSED_FOR_REVIEW:
        console.print(
            f"\n[bold yellow]⏸ Paused for review[/] — inspect "
            f"{result.root / 'output' / 'edit_plan.md'}\n"
            f"Then approve with: [bold]vee review {result.root}[/]")
    else:
        console.print(f"\n[bold red]✗ Failed[/]: {result.error}\n"
                      f"See {result.root / 'work' / 'pipeline.log'}")
        raise typer.Exit(1)
    return result


@app.command()
def run(folder: Path, verbose: bool = typer.Option(False, "-v", "--verbose"),
        config: Path | None = typer.Option(None, "--config", "-c")):
    """Process one project folder end-to-end."""
    _setup_logging(verbose)
    if not folder.exists():
        console.print(f"[red]folder not found:[/] {folder}")
        raise typer.Exit(1)
    cfg = Config.load(config)
    _run_with_progress(folder.resolve(), cfg)


@app.command()
def resume(folder: Path, verbose: bool = typer.Option(False, "-v")):
    """Resume a failed/interrupted project from its last checkpoint."""
    _setup_logging(verbose)
    cfg = Config.load()
    _run_with_progress(folder.resolve(), cfg)


@app.command()
def review(folder: Path, approve: bool = typer.Option(True, "--approve/--inspect")):
    """Approve the edit plan of a paused project and continue rendering."""
    _setup_logging(False)
    folder = folder.resolve()
    if approve:
        approve_plan(folder)
        cfg = Config.load()
        _run_with_progress(folder, cfg)
    else:
        plan = folder / "output" / "edit_plan.md"
        console.print(plan.read_text() if plan.exists()
                      else "[red]no edit plan found[/]")


@app.command()
def daemon(verbose: bool = typer.Option(False, "-v")):
    """Watch the projects directory and process *_undone folders + dashboard."""
    _setup_logging(verbose)
    from .daemon import main as daemon_main
    daemon_main()


@app.command()
def doctor():
    """Check that every external dependency is ready."""
    from .doctor import run_doctor
    raise typer.Exit(run_doctor(console))


@app.command()
def stats():
    """Show learned per-stage processing rates (drives ETAs)."""
    from .progress import StageStats
    s = StageStats()
    console.print("[bold]seconds of processing per minute of footage[/]")
    for stage, rate in s.rates.items():
        console.print(f"  {stage:<12} {rate:6.1f}s")


if __name__ == "__main__":
    app()
