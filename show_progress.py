#!/usr/bin/env python3
"""CLI utility to visualize progress.json with live updates."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table


def find_latest_output_dir(outputs_dir: Path = Path("outputs")) -> Path | None:
    """Find the output directory with the latest timestamp."""
    if not outputs_dir.exists():
        return None
    
    dirs = [d for d in outputs_dir.iterdir() if d.is_dir() and "_" in d.name]
    if not dirs:
        return None
    
    # Sort by timestamp suffix (format: name_YYYYMMDD_HHMMSS)
    def get_timestamp(d: Path) -> str:
        parts = d.name.rsplit("_", 2)
        return f"{parts[-2]}_{parts[-1]}" if len(parts) >= 3 else ""
    
    return max(dirs, key=get_timestamp)


def load_progress(path: Path) -> dict | None:
    """Load progress.json, return None if not found or invalid."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def format_eta(seconds: float | None) -> str:
    """Format seconds into human-readable ETA string."""
    if seconds is None or seconds <= 0:
        return "-"
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    hours = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    return f"{hours}h {mins}m"


def calc_eta(completed: int, pending: int, elapsed_secs: float) -> float | None:
    """Calculate ETA in seconds based on completion rate."""
    if pending == 0 or completed == 0 or elapsed_secs <= 0:
        return None
    rate = completed / elapsed_secs  # items per second
    return pending / rate


def build_display(progress_data: dict, progress_path: Path) -> Table:
    """Build a rich Table showing progress status."""
    # Header info
    run_id = progress_data.get("run_id", "unknown")
    config = progress_data.get("config", "unknown")
    total_papers = progress_data.get("total_papers", 0)
    started_at = progress_data.get("started_at", "")
    last_updated = progress_data.get("last_updated", "")
    
    # Calculate elapsed time for ETA
    elapsed_secs = 0.0
    if started_at:
        try:
            start_dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            elapsed_secs = (datetime.now(start_dt.tzinfo) - start_dt).total_seconds()
        except (ValueError, TypeError):
            pass
    
    # Main table
    table = Table(title=f"📊 Progress: {progress_path.parent.name}", expand=True)
    table.add_column("Strategy", style="cyan", no_wrap=True, min_width=22)
    table.add_column("Progress", justify="center", width=22)
    table.add_column("Done", justify="right", style="green", width=5)
    table.add_column("Fail", justify="right", style="red", width=5)
    table.add_column("Left", justify="right", style="yellow", width=5)
    table.add_column("%", justify="right", style="bold", width=5)
    table.add_column("ETA", justify="right", style="dim", width=8)
    
    strategies = progress_data.get("strategies", {})
    for name, data in strategies.items():
        completed = len(data.get("completed", []))
        failed = len(data.get("failed", []))
        pending = len(data.get("pending", []))
        total = completed + failed + pending
        pct = (completed / total * 100) if total > 0 else 0
        
        # Build progress bar string
        bar_width = 20
        filled = int(bar_width * completed / total) if total > 0 else 0
        failed_blocks = int(bar_width * failed / total) if total > 0 else 0
        bar = "█" * filled + "▓" * failed_blocks + "░" * (bar_width - filled - failed_blocks)
        
        eta = calc_eta(completed, pending, elapsed_secs)
        status = "✅" if pending == 0 and failed == 0 else ("⚠️" if failed > 0 else "🔄")
        table.add_row(
            f"{status} {name}",
            f"[green]{bar}[/green]",
            str(completed),
            str(failed) if failed > 0 else "-",
            str(pending) if pending > 0 else "-",
            f"{pct:.0f}%",
            format_eta(eta),
        )
    
    # Judge progress (if exists)
    judge = progress_data.get("judge")
    if judge:
        table.add_section()
        completed = len(judge.get("completed", []))
        failed = len(judge.get("failed", []))
        pending = len(judge.get("pending", []))
        total = completed + failed + pending
        pct = (completed / total * 100) if total > 0 else 0
        
        bar_width = 20
        filled = int(bar_width * completed / total) if total > 0 else 0
        failed_blocks = int(bar_width * failed / total) if total > 0 else 0
        bar = "█" * filled + "▓" * failed_blocks + "░" * (bar_width - filled - failed_blocks)
        
        eta = calc_eta(completed, pending, elapsed_secs)
        status = "✅" if pending == 0 and failed == 0 else ("⚠️" if failed > 0 else "🔄")
        table.add_row(
            f"{status} [bold]llm_judge[/bold]",
            f"[magenta]{bar}[/magenta]",
            str(completed),
            str(failed) if failed > 0 else "-",
            str(pending) if pending > 0 else "-",
            f"{pct:.0f}%",
            format_eta(eta),
        )
    
    return table


def build_header(progress_data: dict) -> str:
    """Build header text with run metadata."""
    run_id = progress_data.get("run_id", "unknown")
    config = progress_data.get("config", "unknown")
    total = progress_data.get("total_papers", 0)
    started = progress_data.get("started_at", "")[:19].replace("T", " ")
    updated = progress_data.get("last_updated", "")[:19].replace("T", " ")
    
    return (
        f"[bold]Run:[/bold] {run_id}  "
        f"[bold]Config:[/bold] {config}  "
        f"[bold]Papers:[/bold] {total}\n"
        f"[dim]Started: {started} | Last update: {updated}[/dim]"
    )


def main():
    parser = argparse.ArgumentParser(description="Visualize progress.json")
    parser.add_argument(
        "-p", "--path",
        type=Path,
        help="Path to progress.json (default: latest in outputs/)",
    )
    parser.add_argument(
        "-r", "--refresh",
        type=float,
        default=1.0,
        help="Refresh interval in seconds (default: 1.0)",
    )
    args = parser.parse_args()
    
    # Find progress file
    if args.path:
        progress_path = args.path
    else:
        latest_dir = find_latest_output_dir()
        if not latest_dir:
            print("❌ No output directories found in outputs/")
            return 1
        progress_path = latest_dir / "progress.json"
    
    if not progress_path.exists():
        print(f"❌ Progress file not found: {progress_path}")
        return 1
    
    console = Console()
    console.print(f"[dim]Watching: {progress_path}[/dim]\n")
    
    with Live(console=console, refresh_per_second=2) as live:
        try:
            while True:
                data = load_progress(progress_path)
                if data:
                    header = build_header(data)
                    table = build_display(data, progress_path)
                    panel = Panel(table, subtitle=header, border_style="blue")
                    live.update(panel)
                else:
                    live.update("[red]Failed to load progress.json[/red]")
                
                time.sleep(args.refresh)
        except KeyboardInterrupt:
            console.print("\n[dim]Stopped.[/dim]")
    
    return 0


if __name__ == "__main__":
    exit(main())

