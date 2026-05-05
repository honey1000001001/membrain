"""
MemBrain CLI — graph command group

Commands: show, stats
"""

from __future__ import annotations

import typer
from rich.console import Console

from membrain.cli.app import app
from membrain.cli.formatters.tables import (
    format_associations_list,
    format_graph_neighborhood,
)
from membrain.cli.utils.client import get_client

console = Console()

graph_app = typer.Typer(help="Memory graph / association commands")
app.add_typer(graph_app, name="graph")


@graph_app.command("show")
def graph_show(
    memory_id: str = typer.Argument(..., help="Memory ID to show graph for"),
    max_depth: int = typer.Option(2, "--depth", "-d", help="Max traversal depth (1-5)"),
    min_strength: float = typer.Option(0.0, "--min-strength", help="Min edge strength (0-1)"),
) -> None:
    """Show the graph neighborhood around a memory."""
    with get_client() as client:
        resp = client.get(
            f"/memories/{memory_id}/graph",
            params={"max_depth": max_depth, "min_strength": min_strength},
        )
        data = resp.json()

    panel = format_graph_neighborhood(data)
    console.print(panel)


@graph_app.command("stats")
def graph_stats(
    memory_id: str = typer.Option(None, "--memory-id", "-m", help="Filter by memory ID"),
    user_id: str = typer.Option(None, "--user-id", "-u", help="Filter by user ID"),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    page_size: int = typer.Option(50, "--page-size", "-s", help="Page size"),
) -> None:
    """Display association statistics."""
    params: dict = {"page": page, "page_size": page_size}
    if memory_id:
        params["memory_id"] = memory_id
    if user_id:
        params["user_id"] = user_id

    with get_client() as client:
        resp = client.get("/associations", params=params)
        data = resp.json()

    table = format_associations_list(data)
    console.print(table)
