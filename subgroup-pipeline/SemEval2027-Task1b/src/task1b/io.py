"""Read and validate the two files needed by Task 1b.

Task 1b does not run a language model.  It combines:

* ``usages.jsonl``: tells us the period of every word usage; and
* a Task 1a prediction file: tells us the predicted sense cluster(s).

The two files are joined with ``(word, sentence_id)``.  We validate them
strictly because one missing or duplicated usage would change the period
distributions and therefore the final semantic-change ranking.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


UsageKey = tuple[str, str]


def _read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    """Yield ``(line number, JSON object)`` pairs from a JSON Lines file.

    JSONL stores one complete JSON object per line.  Blank lines are ignored,
    but malformed JSON and non-object values are reported with their line
    number so that submission-format errors are easy to locate.
    """
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}: {error}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object on line {line_number} of {path}"
                )
            yield line_number, value


def _nonempty_string(value: Any, field: str, path: Path, line_number: int) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"'{field}' must be a non-empty string on line {line_number} of {path}"
        )
    return value


def load_usages(path: Path) -> dict[UsageKey, dict[str, str]]:
    """Load the identifiers and periods needed by Task 1b.

    We deliberately ignore the sentence text, year and character offsets
    here.  Embedding extraction belongs to Task 1a; Task 1b only needs the
    official ``period_label`` associated with each usage.
    """
    usages: dict[UsageKey, dict[str, str]] = {}
    for line_number, item in _read_jsonl(path):
        missing = {"word", "sentence_id", "period_label"} - item.keys()
        if missing:
            raise ValueError(
                f"Missing {sorted(missing)} on line {line_number} of {path}"
            )
        word = _nonempty_string(item["word"], "word", path, line_number)
        sentence_id = _nonempty_string(
            item["sentence_id"], "sentence_id", path, line_number
        )
        period = _nonempty_string(
            item["period_label"], "period_label", path, line_number
        )
        key = (word, sentence_id)
        if key in usages:
            raise ValueError(f"Duplicate usage {key!r} in {path}")
        usages[key] = {"word": word, "sentence_id": sentence_id, "period": period}
    if not usages:
        raise ValueError(f"No usages found in {path}")
    return usages


def load_cluster_labels(path: Path) -> dict[UsageKey, tuple[int, ...]]:
    """Load official-format Task 1a cluster labels.

    A label is always a list, even when a usage has only one predicted sense:
    ``{"word": "mouse", "sentence_id": "...", "label": [2]}``.
    Multiple integers are allowed because one usage may express several
    senses.  The actual integer names are arbitrary cluster identifiers.
    """
    labels: dict[UsageKey, tuple[int, ...]] = {}
    for line_number, item in _read_jsonl(path):
        missing = {"word", "sentence_id", "label"} - item.keys()
        if missing:
            raise ValueError(
                f"Missing {sorted(missing)} on line {line_number} of {path}"
            )
        word = _nonempty_string(item["word"], "word", path, line_number)
        sentence_id = _nonempty_string(
            item["sentence_id"], "sentence_id", path, line_number
        )
        raw_labels = item["label"]
        if not isinstance(raw_labels, list) or not raw_labels:
            raise ValueError(
                f"'label' must be a non-empty list on line {line_number} of {path}"
            )
        if any(
            not isinstance(label, int) or isinstance(label, bool)
            for label in raw_labels
        ):
            raise ValueError(
                f"Every label must be an integer on line {line_number} of {path}"
            )
        if len(raw_labels) != len(set(raw_labels)):
            raise ValueError(
                f"Labels must be distinct on line {line_number} of {path}"
            )
        key = (word, sentence_id)
        if key in labels:
            raise ValueError(f"Duplicate prediction {key!r} in {path}")
        labels[key] = tuple(raw_labels)
    if not labels:
        raise ValueError(f"No labels found in {path}")
    return labels


def validate_prediction_keys(
    usages: dict[UsageKey, dict[str, str]],
    labels: dict[UsageKey, tuple[int, ...]],
) -> None:
    """Require exactly one prediction for every usage.

    Task 1b must compare like with like.  Extra keys usually indicate that a
    prediction file belongs to another dataset, while missing keys would make
    a period distribution incomplete.  Either case is stopped immediately.
    """
    usage_keys = set(usages)
    label_keys = set(labels)
    unknown = label_keys - usage_keys
    if unknown:
        raise ValueError(f"Unknown prediction usage: {sorted(unknown)[0]!r}")
    missing = usage_keys - label_keys
    if missing:
        raise ValueError(f"Missing prediction for usage: {sorted(missing)[0]!r}")

