"""Run records: logging, run manifests, saved outputs, and model cards."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

TRACKED_LIBRARIES = ("pandas", "numpy", "scikit-learn", "statsmodels", "scipy", "bokeh")


def setup_logging(name: str, log_dir: str | Path) -> logging.Logger:
    """Log to the console and to ``<log_dir>/<name>.log``."""
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)

    log_file = logging.FileHandler(directory / f"{name}.log", encoding="utf-8")
    log_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(log_file)
    return logger


def make_run_id(name: str) -> str:
    return f"{datetime.now():%Y%m%d_%H%M%S}_{name}"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo_root: str | Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in TRACKED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


@dataclass
class RunManifest:
    """Everything needed to reproduce or audit one script run."""

    run_id: str
    script: str
    created_at: str
    input_path: str
    input_sha256: str
    git_commit: str
    parameters: dict
    library_versions: dict
    outputs: list[str] = field(default_factory=list)

    @classmethod
    def start(cls, run_id: str, script: str, input_path: str | Path, parameters: dict, repo_root: str | Path):
        return cls(
            run_id=run_id,
            script=script,
            created_at=datetime.now().isoformat(timespec="seconds"),
            input_path=str(input_path),
            input_sha256=file_sha256(input_path),
            git_commit=git_commit(repo_root),
            parameters=parameters,
            library_versions=library_versions(),
        )

    def add_output(self, path: str | Path) -> Path:
        self.outputs.append(str(path))
        return Path(path)

    def write(self, directory: str | Path) -> Path:
        destination = Path(directory) / "manifest.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(asdict(self), indent=2, default=str), encoding="utf-8")
        return destination


def save_table(df: pd.DataFrame, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False)
    return destination


def save_text(text: str, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    return destination


def markdown_table(df: pd.DataFrame, float_format: str = "{:.6g}") -> str:
    def fmt(value) -> str:
        if isinstance(value, float):
            return float_format.format(value)
        return str(value)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def write_model_card(
    path: str | Path,
    *,
    title: str,
    run_id: str,
    purpose: str,
    data_description: str,
    target: str,
    features: list[str],
    method: str,
    summary: pd.DataFrame,
    verdict: str,
    limitations: list[str],
) -> Path:
    """A one-page Markdown summary of what the model is, how it scored, and where it falls short."""
    lines = [
        f"# Model card: {title}",
        "",
        f"Run: `{run_id}`",
        "",
        "## Purpose",
        purpose,
        "",
        "## Data",
        data_description,
        "",
        "## Target",
        f"`{target}`",
        "",
        "## Features",
        ", ".join(f"`{f}`" for f in features),
        "",
        "## Method",
        method,
        "",
        "## Out-of-sample results (walk-forward average)",
        markdown_table(summary),
        "",
        f"**Verdict:** {verdict}",
        "",
        "## Limitations",
        *[f"- {item}" for item in limitations],
        "- This analysis is for research and education. It is not investment advice.",
        "",
    ]
    return save_text("\n".join(lines), path)
