"""
RUN EVERY STEP IN ORDER
=======================

What this script does
    Runs steps 1 to 5 one after another and stops at the first error. If the sample data
    file is missing it runs step 0 first to create it.

Outputs
    Everything the individual steps produce. The reports to open are listed at the end.

How to run
    python scripts/run_all.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
SAMPLE_CSV = REPO_ROOT / "data" / "sample" / "prices_daily.csv"

STEPS = [
    ["01_clean_prices.py"],
    ["02_explore_data.py"],
    ["03_linear_regression.py"],
    ["04_logistic_regression.py"],
    ["05_glm.py", "--family", "gamma"],
    ["05_glm.py", "--family", "poisson"],
]


def run(step: list[str]) -> None:
    print(f"\n=== Running {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, str(SCRIPTS / step[0]), *step[1:]], check=True, cwd=REPO_ROOT)


def main() -> None:
    if not SAMPLE_CSV.is_file():
        run(["00_make_sample_data.py"])
    for step in STEPS:
        run(step)

    print("\nAll steps finished. Open these reports in your browser:")
    for report in sorted((REPO_ROOT / "reports").glob("*.html")):
        print(f"  {report}")
    print(f"Model outputs, model cards, and run manifests are in {REPO_ROOT / 'outputs'}")


if __name__ == "__main__":
    main()
