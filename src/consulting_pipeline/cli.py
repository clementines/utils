from __future__ import annotations

import functools
import http.server
import socketserver
from pathlib import Path

import typer

from consulting_pipeline.pipeline.runner import load_config, run_pipeline

app = typer.Typer(help="Consulting data pipeline CLI")


def serve_directory(directory: Path, port: int = 8000) -> None:
    """Serve static files from a directory over HTTP."""
    root = directory.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    with socketserver.TCPServer(("", port), handler) as httpd:
        typer.echo(f"Serving {root} at http://localhost:{port}")
        httpd.serve_forever()


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", help="Path to pipeline YAML config"),
) -> None:
    """Run a configured data pipeline."""
    pipeline_config = load_config(config)
    run_pipeline(pipeline_config)


@app.command()
def serve(
    directory: Path = typer.Option(
        Path("reports"),
        "--directory",
        "-d",
        help="Directory to serve static files from",
    ),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind"),
) -> None:
    """Serve static files (reports, HTML previews) over HTTP."""
    try:
        serve_directory(directory, port=port)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


if __name__ == "__main__":
    app()
