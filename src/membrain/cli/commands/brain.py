"""
MemBrain CLI — brain command group

Commands: stats
"""

from __future__ import annotations

import typer
from rich.console import Console

from membrain.cli.app import app
from membrain.cli.formatters.tables import format_stats
from membrain.cli.utils.client import get_client

console = Console()

brain_app = typer.Typer(help="Brain-level commands (stats, management)")
app.add_typer(brain_app, name="brain")


@brain_app.command("stats")
def brain_stats() -> None:
    """Display MemBrain system overview statistics."""
    with get_client() as client:
        resp = client.get("/admin/stats")
        data = resp.json()

    panel = format_stats(data)
    console.print(panel)
