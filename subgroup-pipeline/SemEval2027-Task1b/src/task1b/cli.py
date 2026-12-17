"""Command-line entry point used from PyCharm or a terminal.

Run ``python -m task1b.cli --help`` to see all options.  The CLI only collects
file paths and settings; the actual calculation lives in ``pipeline.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_task1b
from .official_scoring import score_official


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Task 1a cluster labels into consecutive-period "
            "Jensen Shannon semantic-change scores."
        )
    )
    parser.add_argument(
        "--language", default="SV", choices=["EN", "SV", "RU", "NL", "IT", "ES"],
        help="Language code used by the official scorer (default: SV).",
    )
    parser.add_argument(
        "--usages",
        required=True,
        type=Path,
        help="Path to the official usages.jsonl file containing period_label.",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        type=Path,
        help="Path to Task 1a cluster predictions in official JSONL format.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for change_scores.csv, distributions and summary.json.",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        help="Optional gold Task 1a labels for Spearman evaluation.",
    )
    parser.add_argument(
        "--minimum-usages",
        type=int,
        default=10,
        help="Minimum usages required in both periods (default: 10).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_task1b(
        usages_path=args.usages,
        predictions_path=args.predictions,
        output_dir=args.output_dir,
        gold_path=args.gold,
        minimum_usages=args.minimum_usages,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    if args.gold:
        report = score_official(args.predictions, args.gold, args.output_dir, args.language)
        print("OFFICIAL SCORES (use these for reporting):")
        print(json.dumps(report['results'], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

