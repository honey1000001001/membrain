"""
MemBrain CLI — memory command group

Commands: add, search, associate, get, list, edit, forget, export
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from membrain.cli.app import app
from membrain.cli.formatters.tables import (
    format_memory_detail,
    format_memories_list,
    format_search_results,
)
from membrain.cli.utils.client import get_client

console = Console()

memory_app = typer.Typer(help="Memory CRUD commands")
app.add_typer(memory_app, name="memory")


@memory_app.command("add")
def memory_add(
    text: str = typer.Argument(..., help="The memory text content"),
    source_type: str = typer.Option("conversation", "--source-type", "-s", help="Source type"),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
) -> None:
    """Create a new memory."""
    with get_client() as client:
        resp = client.post(
            "/memories",
            data={"text": text, "source_type": source_type, "user_id": user_id},
        )
        data = resp.json()

    mid = data.get("memory_id", "—")
    summary = data.get("summary", "")
    salience = data.get("salience", 0.0)
    emotion = data.get("emotion", {})
    primary_emotion = emotion.get("primary", "neutral") if isinstance(emotion, dict) else "neutral"

    console.print(f"[green bold]✓ Memory created successfully[/]")
    console.print(f"  ID:       {mid}")
    console.print(f"  Summary:  {summary}")
    console.print(f"  Salience: {salience:.2f}")
    console.print(f"  Emotion:  {primary_emotion}")


@memory_app.command("search")
def memory_search(
    query: str = typer.Argument(..., help="Search query text"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results"),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
) -> None:
    """Search memories using multi-channel retrieval."""
    with get_client() as client:
        resp = client.post(
            "/memories/retrieve",
            json={"text": query, "top_k": top_k, "user_id": user_id},
        )
        data = resp.json()

    table = format_search_results(data)
    console.print(table)


@memory_app.command("associate")
def memory_associate(
    source_id: str = typer.Argument(..., help="Source memory ID"),
    target_id: str = typer.Argument(..., help="Target memory ID"),
    association_type: str = typer.Option("thematic", "--type", "-t", help="Association type"),
    strength: float = typer.Option(0.5, "--strength", help="Association strength (0-1)"),
    description: str = typer.Option(None, "--description", "-d", help="Description"),
) -> None:
    """Create an explicit association between two memories."""
    payload: dict = {
        "source_memory_id": source_id,
        "target_memory_id": target_id,
        "association_type": association_type,
        "strength": strength,
    }
    if description:
        payload["description"] = description

    with get_client() as client:
        resp = client.post("/memories/associate", json=payload)
        data = resp.json()

    assoc_id = data.get("association_id", "—")
    console.print(f"[green bold]✓ Association created successfully[/]")
    console.print(f"  ID: {assoc_id}")


@memory_app.command("get")
def memory_get(
    memory_id: str = typer.Argument(..., help="Memory ID"),
) -> None:
    """Get a single memory by ID."""
    with get_client() as client:
        resp = client.get(f"/memories/{memory_id}")
        data = resp.json()

    panel = format_memory_detail(data)
    console.print(panel)


@memory_app.command("list")
def memory_list(
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    page_size: int = typer.Option(20, "--page-size", "-s", help="Page size"),
) -> None:
    """List memories with pagination."""
    with get_client() as client:
        resp = client.get(
            "/memories",
            params={"user_id": user_id, "page": page, "page_size": page_size},
        )
        data = resp.json()

    table = format_memories_list(data)
    console.print(table)


@memory_app.command("edit")
def memory_edit(
    memory_id: str = typer.Argument(..., help="Memory ID to update"),
    content_text: str = typer.Option(None, "--content", "-c", help="New content text"),
    summary: str = typer.Option(None, "--summary", help="New summary"),
    salience: float = typer.Option(None, "--salience", help="New salience (0-1)"),
    topics: str = typer.Option(None, "--topics", help="Comma-separated topics"),
) -> None:
    """Edit an existing memory."""
    payload: dict = {}
    if content_text is not None:
        payload["content_text"] = content_text
    if summary is not None:
        payload["summary"] = summary
    if salience is not None:
        payload["salience"] = salience
    if topics is not None:
        payload["topics"] = [t.strip() for t in topics.split(",") if t.strip()]

    if not payload:
        console.print("[yellow]No fields to update. Use --content, --summary, --salience, or --topics.[/]")
        raise typer.Exit(code=1)

    with get_client() as client:
        resp = client.patch(f"/memories/{memory_id}", json=payload)
        data = resp.json()

    console.print(f"[green bold]✓ Memory updated successfully[/]")
    memory = data.get("memory", {})
    if memory:
        console.print(f"  ID:       {memory.get('memory_id', '—')}")
        console.print(f"  Summary:  {memory.get('summary', '')}")


@memory_app.command("forget")
def memory_forget(
    memory_id: str = typer.Argument(..., help="Memory ID to forget"),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Permanently forget (delete) a memory."""
    if not yes:
        confirm = typer.confirm(f"Are you sure you want to permanently forget memory {memory_id}?")
        if not confirm:
            console.print("[yellow]Cancelled.[/]")
            raise typer.Exit()

    with get_client() as client:
        resp = client.delete(
            f"/memories/{memory_id}/forget",
            params={"user_id": user_id},
        )
        data = resp.json()

    console.print(f"[green bold]✓ Memory forgotten successfully[/]")
    console.print(f"  {json.dumps(data, indent=2)}")


@memory_app.command("export")
def memory_export(
    user_id: str = typer.Argument(..., help="User ID to export"),
    output: str = typer.Option("membrain_export.json", "--output", "-o", help="Output file path"),
) -> None:
    """Export all memories for a user to a JSON file."""
    with get_client() as client:
        resp = client.get(f"/memories/export/{user_id}")
        data = resp.json()

    path = Path(output)
    path.write_text(json.dumps(data, indent=2, default=str))
    console.print(f"[green bold]✓ Exported memories for user '{user_id}' to {path.resolve()}[/]")
