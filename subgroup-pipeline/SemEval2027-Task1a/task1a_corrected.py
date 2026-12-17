#!/usr/bin/env python3
"""Evaluation-ready SemEval 2027 Task 3, Task 1a predictor.

This is a standalone replacement for the prediction/export sections of the
XL_LEXEME_Main_Model notebook.  It deliberately does not require gold labels,
so it can be used on both development and hidden evaluation data.

PyCharm setup
-------------
1. Clone the official XL-LEXEME implementation beside your project and install
   it with ``pip install -e /path/to/xl-lexeme``. Pin the clone to the commit
   agreed by the team. The repository contains ``WordTransformer/`` as a
   package; ``--xl-lexeme-repo`` should normally point to the repository root.
2. Install this script's direct dependencies:
       pip install numpy scikit-learn torch tqdm
3. In "Run > Edit Configurations", set Script parameters, for example:
       --data-root "/path/to/extracted/data"
       --output-dir "/path/to/results/task1a"
       --xl-lexeme-repo "/path/to/xl-lexeme"

Expected data layout
--------------------
DATA_ROOT/
    EN/usages.jsonl
    SV/usages.jsonl
    RU/usages.jsonl
    NL/usages.jsonl
    IT/usages.jsonl
    ES/usages.jsonl

For Swedish development data, DATA_ROOT can instead be the SV directory itself
when --languages SV is used. Never point this script at the old loose Drive
files: extract and use the corrected dev.zip supplied by the organizers.

Output
------
One <LANG>_subtask1.jsonl file per available language and a submission.zip
containing those files at the ZIP root.  Embeddings are cached per language.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from tqdm.auto import tqdm


OFFICIAL_LANGUAGES = ("EN", "SV", "RU", "NL", "IT", "ES")
DEFAULT_MODEL = "pierluigic/xl-lexeme"
DEFAULT_THRESHOLD = 0.375  # selected on Swedish development data only


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing language folders, or one language folder.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Where results are saved."
    )
    parser.add_argument(
        "--xl-lexeme-repo",
        type=Path,
        required=True,
        help="Pinned clone containing the WordTransformer/ package.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=list(OFFICIAL_LANGUAGES),
        choices=OFFICIAL_LANGUAGES,
        help="Languages to process (default: all official languages).",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--device", default=None, help="For example cuda, mps, or cpu (auto if omitted)."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Model cache directory (default: OUTPUT_DIR/model_cache).",
    )
    parser.add_argument(
        "--overwrite-embeddings",
        action="store_true",
        help="Ignore a valid embedding cache and encode again.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input is missing: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}, line {line_number}") from exc
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def validate_usages(rows: list[dict[str, Any]], source: Path) -> None:
    required = {"word", "sentence_id", "text", "start", "end"}
    seen: set[tuple[str, str]] = set()
    for i, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{source}: row {i} is missing {sorted(missing)}")
        text = row["text"]
        start, end = row["start"], row["end"]
        if not isinstance(text, str) or not isinstance(start, int) or not isinstance(end, int):
            raise TypeError(f"{source}: invalid text/start/end types at row {i}")
        if not (0 <= start < end <= len(text)):
            raise ValueError(f"{source}: invalid target offsets at row {i}: {start}:{end}")
        key = (str(row["word"]), str(row["sentence_id"]))
        if key in seen:
            raise ValueError(f"{source}: duplicate usage key {key}")
        seen.add(key)


def usage_fingerprint(rows: Iterable[dict[str, Any]]) -> str:
    """Detect stale caches without relying on fixed row counts or dimensions."""
    digest = hashlib.sha256()
    for row in rows:
        payload = [row["word"], str(row["sentence_id"]), row["text"], row["start"], row["end"]]
        digest.update(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_word_transformer(repo: Path):
    repo = repo.expanduser().resolve()

    # Official layout: <repo>/WordTransformer/WordTransformer.py.  Also accept
    # the WordTransformer package directory itself to make PyCharm setup less
    # error-prone.
    if (repo / "WordTransformer" / "WordTransformer.py").is_file():
        import_root = repo
        module_file = repo / "WordTransformer" / "WordTransformer.py"
    elif repo.name == "WordTransformer" and (repo / "WordTransformer.py").is_file():
        import_root = repo.parent
        module_file = repo / "WordTransformer.py"
    else:
        raise FileNotFoundError(
            "Could not find the official XL-LEXEME package. Expected either "
            f"{repo / 'WordTransformer' / 'WordTransformer.py'} or "
            f"{repo / 'WordTransformer.py'}."
        )

    sys.path.insert(0, str(import_root))
    from WordTransformer import InputExample, WordTransformer  # type: ignore

    print(f"Loaded WordTransformer package from: {module_file.parent}")
    return WordTransformer, InputExample


def encode_or_load(
    rows: list[dict[str, Any]],
    cache_path: Path,
    meta_path: Path,
    model: Any,
    input_example_class: Any,
    overwrite: bool,
) -> np.ndarray:
    fingerprint = usage_fingerprint(rows)
    if cache_path.is_file() and meta_path.is_file() and not overwrite:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        cached = np.load(cache_path, allow_pickle=False)
        if metadata.get("fingerprint") == fingerprint and cached.shape[0] == len(rows):
            validate_embeddings(cached, cache_path)
            print(f"Using cached embeddings: {cache_path}")
            return cached
        print(f"Ignoring stale or incompatible cache: {cache_path}")

    vectors: list[np.ndarray] = []
    for row in tqdm(rows, desc=f"Encoding {cache_path.stem}"):
        example = input_example_class(
            texts=row["text"], positions=[row["start"], row["end"]]
        )
        vector = np.asarray(model.encode(example), dtype=np.float32).reshape(-1)
        vectors.append(vector)

    embeddings = np.stack(vectors)
    validate_embeddings(embeddings, cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings, allow_pickle=False)
    meta_path.write_text(
        json.dumps(
            {"fingerprint": fingerprint, "rows": len(rows), "dimension": embeddings.shape[1]},
            indent=2,
        ),
        encoding="utf-8",
    )
    return embeddings


def validate_embeddings(embeddings: np.ndarray, source: Path) -> None:
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError(f"Invalid embedding shape from {source}: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"NaN or infinite values found in embeddings from {source}")
    norms = np.linalg.norm(embeddings, axis=1)
    zero_rows = np.flatnonzero(norms <= np.finfo(embeddings.dtype).eps)
    if zero_rows.size:
        raise ValueError(
            f"Cosine clustering cannot use zero vectors from {source}; rows: "
            f"{zero_rows[:10].tolist()}"
        )


def predict(rows: list[dict[str, Any]], embeddings: np.ndarray, threshold: float):
    if threshold <= 0:
        raise ValueError("--threshold must be greater than zero")
    word_indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        word_indices[str(row["word"])].append(index)

    labels = np.empty(len(rows), dtype=np.int64)
    for word, indices in word_indices.items():
        # sklearn's agglomerative clustering requires at least two samples.
        if len(indices) == 1:
            labels[indices[0]] = 0
            continue
        word_vectors = embeddings[indices]
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=threshold,
        )
        labels[indices] = clusterer.fit_predict(word_vectors)

    return [
        {
            "word": row["word"],
            "sentence_id": str(row["sentence_id"]),
            "label": [int(labels[i])],
        }
        for i, row in enumerate(rows)
    ]


def write_and_validate_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: set[tuple[str, str]] = set()
    for row in rows:
        if set(row) != {"word", "sentence_id", "label"}:
            raise ValueError(f"Invalid output fields: {row.keys()}")
        if not row["label"] or not all(isinstance(value, int) for value in row["label"]):
            raise ValueError(f"Invalid label for {row['word']};{row['sentence_id']}")
        key = (str(row["word"]), str(row["sentence_id"]))
        if key in keys:
            raise ValueError(f"Duplicate prediction key: {key}")
        keys.add(key)

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Independent reload catches serialization and row-count problems.
    saved = read_jsonl(path)
    if saved != rows:
        raise RuntimeError(f"Saved output did not round-trip correctly: {path}")


def language_dir(data_root: Path, language: str, requested_count: int) -> Path:
    nested = data_root / language
    if nested.is_dir():
        return nested
    if requested_count == 1 and (data_root / "usages.jsonl").is_file():
        return data_root
    raise FileNotFoundError(f"Could not find {language}/usages.jsonl under {data_root}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache_dir or (args.output_dir / "model_cache")).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Set these before importing/loading XL-LEXEME so Hugging Face never needs
    # to write to an inaccessible or machine-specific ~/.cache directory.
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "hub"))
    WordTransformer, InputExample = load_word_transformer(args.xl_lexeme_repo)
    model_kwargs = {"cache_folder": str(cache_dir)}
    if args.device:
        model_kwargs["device"] = args.device
    model = WordTransformer(args.model, **model_kwargs)

    output_files: list[Path] = []
    for language in args.languages:
        source_dir = language_dir(args.data_root, language, len(args.languages))
        usages_file = source_dir / "usages.jsonl"
        rows = read_jsonl(usages_file)
        validate_usages(rows, usages_file)

        embeddings = encode_or_load(
            rows=rows,
            cache_path=args.output_dir / f"{language}_target_embeddings.npy",
            meta_path=args.output_dir / f"{language}_embedding_metadata.json",
            model=model,
            input_example_class=InputExample,
            overwrite=args.overwrite_embeddings,
        )
        predictions = predict(rows, embeddings, args.threshold)
        output_path = args.output_dir / f"{language}_subtask1.jsonl"
        write_and_validate_predictions(output_path, predictions)
        output_files.append(output_path)
        print(f"{language}: wrote {len(predictions)} predictions to {output_path}")

    zip_path = args.output_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for output_file in output_files:
            archive.write(output_file, arcname=output_file.name)
    with zipfile.ZipFile(zip_path) as archive:
        expected = [path.name for path in output_files]
        if archive.namelist() != expected or archive.testzip() is not None:
            raise RuntimeError(f"Submission ZIP validation failed: {zip_path}")

    print(f"Submission ready: {zip_path}")
    print(f"Languages: {', '.join(args.languages)} | threshold: {args.threshold}")


if __name__ == "__main__":
    main()
