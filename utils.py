"""Deprecated: use `pipeline serve --directory reports` instead."""

from pathlib import Path

from consulting_pipeline.cli import serve_directory

if __name__ == "__main__":
    serve_directory(Path(__file__).parent / "reports")
