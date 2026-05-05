"""
MemBrain CLI — service command group

Commands: health, status
"""

from __future__ import annotations

import typer
from rich.console import Console

from membrain.cli.app import app
from membrain.cli.formatters.tables import format_health, format_stats
from membrain.cli.utils.client import get_client

console = Console()

service_app = typer.Typer(help="Service management commands")
app.add_typer(service_app, name="service")


@service_app.command("health")
def health() -> None:
    """Check the health of all MemBrain components."""
    with get_client() as client:
        resp = client.get("/health")
        data = resp.json()
    table = format_health(data)
    console.print(table)


@service_app.command("status")
def status() -> None:
    """Show service status (health + stats combined)."""
    with get_client() as client:
        health_resp = client.get("/health")
        health_data = health_resp.json()

        stats_resp = client.get("/admin/stats")
        stats_data = stats_resp.json()

    console.print(format_health(health_data))
    console.print()
    console.print(format_stats(stats_data))
