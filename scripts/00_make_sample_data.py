"""
STEP 0 - CREATE THE SAMPLE PRICE FILE
=====================================

What this script does
    Builds a realistic but made-up file of daily stock prices for three tickers,
    then deliberately damages it the way real data vendors do: missing days,
    a long gap, blank prices, one bad price spike, duplicate rows, and messy
    ticker names. Step 1 (01_clean_prices.py) repairs these problems.

    You only need this script if the sample file is missing or you want a
    different sample. The repository already includes the file.

Input
    None. The data is generated from a random seed, so it is identical every run.

Output
    data/sample/prices_daily.csv   columns: date, ticker, close, volume

How to run
    python scripts/00_make_sample_data.py
    python scripts/00_make_sample_data.py --seed 11

What to change
    Edit the CONFIG section below (tickers, dates, seed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # lets the script run without "pip install -e ."

from consulting_pipeline.domains.finance.synthetic import (  # noqa: E402
    add_data_issues,
    make_sample_prices,
)

# ----------------------------------------------------------------------------
# CONFIG - change these values to customize the sample
# ----------------------------------------------------------------------------
OUTPUT_CSV = REPO_ROOT / "data" / "sample" / "prices_daily.csv"
TICKERS = ("ACME", "GLOBEX", "INITECH")
START_DATE = "2022-01-03"
END_DATE = "2024-12-31"
SEED = 7


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create the sample daily price file.")
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV, help="Where to write the CSV")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (same seed = same data)")
    args = parser.parse_args(argv)

    # Step 1: generate clean prices.
    clean = make_sample_prices(tickers=TICKERS, start=START_DATE, end=END_DATE, seed=args.seed)

    # Step 2: add the kinds of problems found in real vendor files.
    messy = add_data_issues(clean, seed=args.seed)

    # Step 3: save.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    messy.to_csv(args.output, index=False)

    print(f"Wrote {len(messy):,} rows for {len(TICKERS)} tickers to {args.output}")
    print("Next step: python scripts/01_clean_prices.py")


if __name__ == "__main__":
    main()
