"""
MemBrain CLI — Main Entry Point

This module is the entry point for the `membrain` CLI command.
It imports all command groups and defines the top-level app.

Usage:
    membrain --version
    membrain service health
    membrain memory add 'Hello world'
    membrain memory search 'greeting'
    membrain brain stats
"""

from __future__ import annotations

import typer

from membrain.cli.app import app  # noqa: F401

# Import command groups — each registers itself with the app via app.add_typer()
from membrain.cli.commands import service  # noqa: F401
from membrain.cli.commands import memory  # noqa: F401
from membrain.cli.commands import graph  # noqa: F401
from membrain.cli.commands import brain  # noqa: F401

__version__ = "0.1.0"


@app.callback(invoke_without_command=True)
def main(
    version: bool = typer.Option(
        False, "--version", "-V", help="Show version and exit", is_eager=True
    ),
) -> None:
    """MemBrain CLI — Associative Memory Engine.

    Manage memories, associations, and brain operations from the command line.
    """
    if version:
        typer.echo(f"membrain {__version__}")
        raise typer.Exit()


def cli_main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    cli_main()
