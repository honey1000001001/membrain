"""
MemBrain CLI — Rich Table Formatters

Functions that convert API response data into Rich Table/Panel objects
for beautiful terminal output.
"""

from __future__ import annotations

from typing import Any

from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# ── Health ────────────────────────────────────

def format_health(data: dict[str, Any]) -> Table:
    """Format /health response as a Rich table."""
    table = Table(
        title="MemBrain Health Status",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Latency")
    table.add_column("Message")

    overall = data.get("status", "unknown")
    version = data.get("version", "unknown")

    components = data.get("components", {})
    for name, info in components.items():
        status = info.get("status", "unknown") if isinstance(info, dict) else str(info)
        latency = info.get("latency_ms") if isinstance(info, dict) else None
        message = info.get("message", "") if isinstance(info, dict) else ""

        status_text = Text()
        if status == "ok":
            status_text.append("● OK", style="green bold")
        else:
            status_text.append("● ERROR", style="red bold")

        latency_str = f"{latency:.1f}ms" if latency is not None else "—"

        table.add_row(name, status_text, latency_str, message or "")

    # Footer with overall status
    overall_style = "green" if overall == "healthy" else "red"
    table.add_section()
    table.add_row(
        Text("Overall", style="bold"),
        Text(overall.upper(), style=f"{overall_style} bold"),
        "",
        Text(f"v{version}", style="dim"),
    )

    return table


# ── Memory List ───────────────────────────────

def format_memories_list(data: dict[str, Any]) -> Table:
    """Format paginated memory list as a Rich table."""
    table = Table(
        title="Memories",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
        show_lines=True,
    )
    table.add_column("ID", style="dim", max_width=36)
    table.add_column("Summary", max_width=50)
    table.add_column("Salience", justify="center")
    table.add_column("Level", justify="center")
    table.add_column("Source", justify="center")
    table.add_column("Access #", justify="right")
    table.add_column("Created", style="dim")

    items = data.get("items", [])
    for item in items:
        mid = str(item.get("memory_id", ""))[:8] + "…"
        summary = item.get("summary", "") or item.get("content_text", "")[:80] or "(no summary)"
        salience = item.get("salience", 0.0)
        sal_color = "green" if salience >= 0.7 else "yellow" if salience >= 0.4 else "red"
        level = item.get("memory_level", "—")
        source = item.get("source_type", "—")
        access_count = str(item.get("access_count", 0))
        created = str(item.get("created_at", ""))[:19]

        table.add_row(
            mid,
            summary,
            Text(f"{salience:.2f}", style=sal_color),
            level,
            source,
            access_count,
            created,
        )

    pagination = data.get("pagination", {})
    if pagination:
        page = pagination.get("page", 1)
        total_pages = pagination.get("total_pages", 1)
        total = pagination.get("total", 0)
        table.add_section()
        table.add_row(
            Text(f"Page {page}/{total_pages}", style="dim"),
            Text(f"{total} total memories", style="dim"),
            "",
            "",
            "",
            "",
            "",
        )

    return table


# ── Memory Detail ─────────────────────────────

def format_memory_detail(data: dict[str, Any]) -> Panel:
    """Format a single memory as a Rich panel."""
    lines = []
    mid = data.get("memory_id", "—")
    lines.append(f"[bold cyan]ID:[/]            {mid}")
    lines.append(f"[bold cyan]User:[/]          {data.get('user_id', '—')}")
    lines.append(f"[bold cyan]Source:[/]        {data.get('source_type', '—')}")
    lines.append(f"[bold cyan]Modality:[/]      {data.get('modality_type', '—')}")
    lines.append(f"[bold cyan]Level:[/]         {data.get('memory_level', '—')}")
    lines.append("")

    content = data.get("content_text", "")
    if content:
        lines.append(f"[bold cyan]Content:[/]")
        lines.append(f"  {content}")
        lines.append("")

    summary = data.get("summary", "")
    if summary:
        lines.append(f"[bold cyan]Summary:[/]")
        lines.append(f"  {summary}")
        lines.append("")

    salience = data.get("salience", 0.0)
    sal_color = "green" if salience >= 0.7 else "yellow" if salience >= 0.4 else "red"
    lines.append(f"[bold cyan]Salience:[/]      [{sal_color}]{salience:.2f}[/]")

    emotion = data.get("emotion", {})
    if emotion:
        primary = emotion.get("primary", "—")
        valence = emotion.get("valence", "—")
        lines.append(f"[bold cyan]Emotion:[/]       {primary} (valence: {valence})")

    cues = data.get("cues", {})
    if cues:
        topics = cues.get("topics", [])
        entities = cues.get("entities", [])
        scene = cues.get("scene", "")
        if topics:
            lines.append(f"[bold cyan]Topics:[/]        {', '.join(topics)}")
        if entities:
            entity_strs = [e.get("name", str(e)) if isinstance(e, dict) else str(e) for e in entities]
            lines.append(f"[bold cyan]Entities:[/]      {', '.join(entity_strs)}")
        if scene:
            lines.append(f"[bold cyan]Scene:[/]         {scene}")

    lines.append("")
    lines.append(f"[bold cyan]Access count:[/]  {data.get('access_count', 0)}")
    lines.append(f"[bold cyan]Decay factor:[/]  {data.get('decay_factor', 1.0):.4f}")
    lines.append(f"[bold cyan]Consolidation:[/] {data.get('consolidation_level', 0.0):.4f}")
    lines.append(f"[bold cyan]Encrypted:[/]     {'Yes' if data.get('is_encrypted') else 'No'}")
    lines.append(f"[bold cyan]Created:[/]       {str(data.get('created_at', ''))[:19]}")
    lines.append(f"[bold cyan]Updated:[/]       {str(data.get('updated_at', ''))[:19]}")

    last_accessed = data.get("last_accessed_at")
    if last_accessed:
        lines.append(f"[bold cyan]Last accessed:[/] {str(last_accessed)[:19]}")

    content_str = "\n".join(lines)
    return Panel(content_str, title="[bold]Memory Detail[/]", border_style="cyan")


# ── Search Results ────────────────────────────

def format_search_results(data: dict[str, Any]) -> Table:
    """Format retrieval search results as a Rich table."""
    table = Table(
        title="Search Results",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
        show_lines=True,
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("ID", style="dim", max_width=14)
    table.add_column("Summary / Content", max_width=45)
    table.add_column("Score", justify="center")
    table.add_column("Semantic", justify="center", style="dim")
    table.add_column("Cue", justify="center", style="dim")
    table.add_column("Emotion", justify="center", style="dim")
    table.add_column("Path", style="dim")

    results = data.get("results", [])
    for i, result in enumerate(results, 1):
        memory = result.get("memory", {})
        mid = str(memory.get("memory_id", ""))[:8] + "…"
        summary = memory.get("summary", "") or memory.get("content_text", "")[:60] or "(no summary)"

        final_score = result.get("final_score", 0.0)
        score_color = "green" if final_score >= 0.7 else "yellow" if final_score >= 0.4 else "red"

        table.add_row(
            str(i),
            mid,
            summary[:45],
            Text(f"{final_score:.3f}", style=score_color),
            f"{result.get('semantic_score', 0):.3f}",
            f"{result.get('cue_score', 0):.3f}",
            f"{result.get('emotion_score', 0):.3f}",
            " → ".join(result.get("retrieval_path", [])),
        )

    # Footer with metadata
    total_candidates = data.get("total_candidates", 0)
    retrieval_time = data.get("retrieval_time_ms", 0.0)
    channels = data.get("channels_used", [])
    table.add_section()
    table.add_row(
        "",
        "",
        Text(f"{total_candidates} candidates", style="dim"),
        Text(f"{retrieval_time:.1f}ms", style="dim"),
        "",
        "",
        "",
        Text(f"channels: {', '.join(channels)}", style="dim"),
    )

    return table


# ── Stats ─────────────────────────────────────

def format_stats(data: dict[str, Any]) -> Panel:
    """Format /admin/stats response as a Rich panel."""
    lines = []
    lines.append(f"[bold cyan]Total Memories:[/]      {data.get('total_memories', 0)}")
    lines.append(f"[bold cyan]Total Associations:[/]  {data.get('total_associations', 0)}")
    lines.append(f"[bold cyan]Total Users:[/]         {data.get('total_users', 0)}")
    lines.append("")

    storage = data.get("storage_stats", {})
    if storage:
        lines.append("[bold]Storage Backends:[/]")
        for backend, status in storage.items():
            icon = "●" if status == "connected" else "○"
            color = "green" if status == "connected" else "red"
            lines.append(f"  [{color}]{icon}[/] {backend}: {status}")

    retrieval = data.get("retrieval_stats", {})
    if retrieval:
        lines.append("")
        lines.append("[bold]Retrieval Stats:[/]")
        for key, value in retrieval.items():
            lines.append(f"  {key}: {value}")

    content_str = "\n".join(lines)
    return Panel(content_str, title="[bold]MemBrain System Stats[/]", border_style="cyan")


# ── Associations List ─────────────────────────

def format_associations_list(data: dict[str, Any]) -> Table:
    """Format association list as a Rich table."""
    table = Table(
        title="Associations",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
        show_lines=True,
    )
    table.add_column("ID", style="dim", max_width=14)
    table.add_column("Source", style="dim", max_width=14)
    table.add_column("Target", style="dim", max_width=14)
    table.add_column("Type", justify="center")
    table.add_column("Strength", justify="center")
    table.add_column("Description", max_width=30)
    table.add_column("Reinforced #", justify="right")

    items = data.get("items", [])
    for item in items:
        aid = str(item.get("association_id", ""))[:8] + "…"
        source = str(item.get("source_memory_id", ""))[:8] + "…"
        target = str(item.get("target_memory_id", ""))[:8] + "…"
        atype = item.get("association_type", "—")
        strength = item.get("strength", 0.0)
        strength_color = "green" if strength >= 0.7 else "yellow" if strength >= 0.4 else "red"
        desc = item.get("description", "") or "—"
        reinforced = str(item.get("reinforcement_count", 0))

        table.add_row(
            aid, source, target, atype,
            Text(f"{strength:.2f}", style=strength_color),
            desc[:30], reinforced,
        )

    return table


# ── Graph Neighborhood ────────────────────────

def format_graph_neighborhood(data: dict[str, Any]) -> Panel:
    """Format graph neighborhood as a Rich panel."""
    lines = []

    center = data.get("center_memory_id", "—")
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    lines.append(f"[bold cyan]Center Memory:[/] {center}")
    lines.append(f"[bold cyan]Nodes:[/]         {len(nodes)}")
    lines.append(f"[bold cyan]Edges:[/]         {len(edges)}")
    lines.append("")

    if nodes:
        lines.append("[bold]Nodes:[/]")
        for node in nodes:
            nid = str(node.get("memory_id", ""))[:8]
            summary = node.get("summary", "")[:40]
            depth = node.get("depth", 0)
            salience = node.get("salience", 0.0)
            emotion = node.get("emotion_primary", "neutral")
            indent = "  " * depth
            lines.append(f"  {indent}[dim]{nid}[/] [{emotion}] {summary} (sal:{salience:.2f})")

    if edges:
        lines.append("")
        lines.append("[bold]Edges:[/]")
        for edge in edges:
            src = str(edge.get("source_memory_id", ""))[:8]
            tgt = str(edge.get("target_memory_id", ""))[:8]
            atype = edge.get("association_type", "—")
            strength = edge.get("strength", 0.0)
            desc = edge.get("description", "") or ""
            lines.append(f"  {src} → {tgt}  [{atype}] str={strength:.2f} {desc}")

    content_str = "\n".join(lines)
    return Panel(content_str, title="[bold]Memory Graph[/]", border_style="cyan")
