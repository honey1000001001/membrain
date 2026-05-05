"""
MemBrain CLI — Typer App Configuration
"""

import typer

app = typer.Typer(
    name="membrain",
    help="MemBrain CLI — Associative Memory Engine",
    no_args_is_help=True,
    add_completion=False,
)
