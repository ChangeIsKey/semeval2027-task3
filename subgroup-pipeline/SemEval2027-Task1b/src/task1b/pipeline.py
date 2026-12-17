"""Convert Task 1a sense clusters into Task 1b semantic-change scores.

The complete data flow is::

    Task 1a labels
        -> fractional sense counts for each word and period
        -> normalized sense distributions
        -> Jensen-Shannon distance for consecutive periods
        -> one global ranking of word-period pairs
        -> optional Spearman comparison with development gold labels

No encoder is used here.  XLM-R, XL-LEXEME or another encoder belongs to the
Task 1a system that produced the cluster labels.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io import load_cluster_labels, load_usages, validate_prediction_keys
from .metrics import jensen_shannon_distance, period_sort_key, spearman_correlation


Counts = dict[str, dict[str, Counter[int]]]


def build_fractional_counts(
    usages: dict[tuple[str, str], dict[str, str]],
    labels: dict[tuple[str, str], tuple[int, ...]],
) -> tuple[Counts, dict[str, dict[str, int]]]:
    """Count sense mass and raw usages for every word and period.

    A single-label usage contributes 1.0 to its cluster.  If a usage has two
    labels, it contributes 0.5 to each; with three labels, 1/3 to each.  This
    ensures every sentence contributes a total mass of exactly 1.0 and avoids
    over-counting ambiguous usages.

    ``usage_counts`` is kept separately because the official minimum-usage
    rule counts sentences, not fractional label mass.
    """
    counts: defaultdict[str, defaultdict[str, Counter[int]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    usage_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for key, usage in usages.items():
        word = usage["word"]
        period = usage["period"]
        usage_counts[word][period] += 1
        # Split one usage equally across all senses assigned by Task 1a.
        weight = 1.0 / len(labels[key])
        for label in labels[key]:
            counts[word][period][label] += weight
    return (
        {word: dict(periods) for word, periods in counts.items()},
        {word: dict(periods) for word, periods in usage_counts.items()},
    )


def normalize_counter(counter: Counter[int], labels: list[int]) -> list[float]:
    """Return probabilities in the supplied, shared label order.

    Using a shared order matters: position 0 must represent the same sense in
    both periods before their distributions can be compared.
    """
    total = sum(counter.values())
    if total <= 0:
        raise ValueError("Cannot normalize an empty sense distribution")
    return [counter.get(label, 0.0) / total for label in labels]


def calculate_change_scores(
    counts: Counts,
    usage_counts: dict[str, dict[str, int]],
    minimum_usages: int = 10,
) -> list[dict[str, Any]]:
    """Calculate semantic change between every consecutive period pair.

    Suppose a word appears in periods T1, T2 and T3.  We create scores for
    T1->T2 and T2->T3, but not T1->T3.  A pair is marked ``included=False``
    when either period contains fewer than ``minimum_usages`` sentences.  We
    still write it to the diagnostic CSV, but exclude it from Spearman.
    """
    rows: list[dict[str, Any]] = []
    for word in sorted(counts):
        ordered_periods = sorted(counts[word], key=period_sort_key)
        if len(ordered_periods) < 2:
            raise ValueError(f"{word!r} has fewer than two periods")
        for previous, current in zip(ordered_periods, ordered_periods[1:]):
            previous_n = usage_counts[word][previous]
            current_n = usage_counts[word][current]
            included = previous_n >= minimum_usages and current_n >= minimum_usages
            # Include the union of senses.  A sense absent from one period is
            # represented by probability 0 rather than being dropped.
            labels = sorted(set(counts[word][previous]) | set(counts[word][current]))
            previous_distribution = normalize_counter(counts[word][previous], labels)
            current_distribution = normalize_counter(counts[word][current], labels)
            score = jensen_shannon_distance(
                previous_distribution, current_distribution
            )
            rows.append(
                {
                    "pair_id": f"{word}_{previous}_{current}",
                    "word": word,
                    "previous_period": previous,
                    "current_period": current,
                    "previous_usages": previous_n,
                    "current_usages": current_n,
                    "included": included,
                    "js_distance": score,
                }
            )
    return rows


def _distribution_rows(counts: Counts) -> list[dict[str, Any]]:
    """Flatten nested counts into human-readable diagnostic CSV rows."""
    rows: list[dict[str, Any]] = []
    for word in sorted(counts):
        for period in sorted(counts[word], key=period_sort_key):
            total = sum(counts[word][period].values())
            for label in sorted(counts[word][period]):
                weight = counts[word][period][label]
                rows.append(
                    {
                        "word": word,
                        "period": period,
                        "label": label,
                        "fractional_count": weight,
                        "probability": weight / total,
                    }
                )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _scores_by_id(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Index only evaluator-eligible period pairs by their stable ID."""
    return {
        row["pair_id"]: row["js_distance"]
        for row in rows
        if row["included"]
    }


def run_task1b(
    usages_path: Path,
    predictions_path: Path,
    output_dir: Path,
    gold_path: Path | None = None,
    minimum_usages: int = 10,
) -> dict[str, Any]:
    """Run the complete Task 1b pipeline.

    Parameters
    ----------
    usages_path:
        Official ``usages.jsonl`` containing each usage's ``period_label``.
    predictions_path:
        Task 1a output containing the predicted cluster label list per usage.
    output_dir:
        Directory in which the diagnostic CSV files and summary are written.
    gold_path:
        Optional Task 1a gold labels.  Use this only for development data; the
        hidden evaluation set will not provide it.
    minimum_usages:
        Minimum number of sentences required in both periods of a comparison.
    """
    if minimum_usages < 1:
        raise ValueError("minimum_usages must be at least 1")
    # Step 1: load the official periods and Task 1a predictions, then confirm
    # that the two files contain exactly the same usage identifiers.
    usages = load_usages(usages_path)
    predictions = load_cluster_labels(predictions_path)
    validate_prediction_keys(usages, predictions)
    # Step 2: convert usage-level cluster assignments into period-level counts.
    predicted_counts, usage_counts = build_fractional_counts(usages, predictions)
    # Step 3: compare each period with the immediately following period.
    predicted_rows = calculate_change_scores(
        predicted_counts, usage_counts, minimum_usages
    )

    # Step 4: write inspectable intermediate results.  These files are useful
    # for explaining the method and finding unexpected distributions.
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "change_scores.csv",
        predicted_rows,
        [
            "pair_id",
            "word",
            "previous_period",
            "current_period",
            "previous_usages",
            "current_usages",
            "included",
            "js_distance",
        ],
    )
    distributions = _distribution_rows(predicted_counts)
    _write_csv(
        output_dir / "sense_distributions.csv",
        distributions,
        ["word", "period", "label", "fractional_count", "probability"],
    )

    included_rows = [row for row in predicted_rows if row["included"]]
    included_scores = [float(row["js_distance"]) for row in included_rows]
    if not all(math.isfinite(score) and 0.0 <= score <= 1.0 for score in included_scores):
        raise ValueError("Task 1b produced a non-finite or out-of-range JSD score")
    summary: dict[str, Any] = {
        "usages": len(usages),
        "words": len({key[0] for key in usages}),
        "period_pairs_total": len(predicted_rows),
        "period_pairs_included": len(included_rows),
        "period_pairs_excluded": len(predicted_rows) - len(included_rows),
        "minimum_usages": minimum_usages,
        # Cluster IDs are local to a target word, so (word, label) is the
        # unique sense identity; integer label 0 for two words is not shared.
        "predicted_clusters": len(
            {
                (word, label)
                for (word, _sentence_id), values in predictions.items()
                for label in values
            }
        ),
        "js_distance_min": min(included_scores) if included_scores else None,
        "js_distance_max": max(included_scores) if included_scores else None,
        "js_distance_mean": statistics.fmean(included_scores) if included_scores else None,
        "spearman_correlation": None,
        # The official evaluator maps an undefined/NaN Spearman value to 0.
        "diagnostic_spearman_score": None,
    }

    if gold_path is not None:
        # Development-only evaluation: repeat the same calculation using gold
        # sense labels and compare the two global rankings with Spearman.
        gold = load_cluster_labels(gold_path)
        validate_prediction_keys(usages, gold)
        gold_counts, _ = build_fractional_counts(usages, gold)
        gold_rows = calculate_change_scores(gold_counts, usage_counts, minimum_usages)
        predicted_by_id = _scores_by_id(predicted_rows)
        gold_by_id = _scores_by_id(gold_rows)
        shared_ids = sorted(set(predicted_by_id) & set(gold_by_id))
        if set(shared_ids) != set(predicted_by_id) or set(shared_ids) != set(gold_by_id):
            raise ValueError("Predicted and gold eligible period-pair IDs do not match")
        summary["gold_period_pairs"] = len(shared_ids)
        correlation = spearman_correlation(
            [predicted_by_id[pair_id] for pair_id in shared_ids],
            [gold_by_id[pair_id] for pair_id in shared_ids],
        )
        summary["spearman_correlation"] = correlation
        summary["diagnostic_spearman_score"] = (
            float(correlation) if correlation is not None else 0.0
        )

        # A development-only audit table makes score differences inspectable.
        # It is not a submission file and is never created without --gold.
        audit_rows = [
            {
                "pair_id": pair_id,
                "predicted_js_distance": predicted_by_id[pair_id],
                "gold_js_distance": gold_by_id[pair_id],
                "absolute_error": abs(
                    predicted_by_id[pair_id] - gold_by_id[pair_id]
                ),
            }
            for pair_id in shared_ids
        ]
        _write_csv(
            output_dir / "development_pair_audit.csv",
            audit_rows,
            [
                "pair_id",
                "predicted_js_distance",
                "gold_js_distance",
                "absolute_error",
            ],
        )

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return summary

