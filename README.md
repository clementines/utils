# consulting-pipeline

Reusable, config-driven data pipelines for consulting engagements (healthcare, finance, SaaS).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
```

## Run a pipeline

Synthetic prices (finance demo):

```bash
pipeline run --config configs/clients/saas_demo.yaml
```

Writes parquet to `data/processed/` and a chart to `reports/`.

CSV cleaning (SaaS customers):

```bash
pipeline run --config configs/clients/saas_customers.yaml
```

Reads `data/raw/saas_customers.csv`, strips whitespace from text columns, and writes `data/processed/saas_customers_clean.csv`.

## Serve reports

```bash
pipeline serve --directory reports --port 8000
```

Replaces the old `utils.py` static file server (no working-directory change required).

## Project layout

```
configs/                  # YAML configs per client/engagement
data/                     # raw / interim / processed (gitignored)
src/consulting_pipeline/  # installable package
  io/                     # readers, writers, schemas
  core/                   # domain-agnostic transforms
  domains/                # vertical-specific logic (finance, etc.)
  pipeline/               # step registry and runner
  viz/                    # chart helpers
tests/                    # unit tests
```

## Adding steps

1. Implement a function in the appropriate module (`core/`, `domains/`, `io/`, `viz/`).
2. Register it in `pipeline/steps.py` under `STEP_REGISTRY`.
3. Reference the step name in a client YAML under `configs/clients/`.

## Legacy scripts

- `munge.py` — thin wrapper around the demo pipeline config
- `utils.py` — thin wrapper around `pipeline serve`
