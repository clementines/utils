"""Deprecated: use `pipeline run --config configs/clients/saas_demo.yaml` instead."""

from pathlib import Path

from consulting_pipeline.pipeline.runner import load_config, run_pipeline

if __name__ == "__main__":
    config_path = Path(__file__).parent / "configs/clients/saas_demo.yaml"
    run_pipeline(load_config(config_path))
