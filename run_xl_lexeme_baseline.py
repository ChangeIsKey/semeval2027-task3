from WordTransformer import WordTransformer, InputExample
import argparse
from sklearn.cluster import AgglomerativeClustering
import numpy as np
from pathlib import Path
import json
import zipfile


def cluster_vectors(
    vectors: np.ndarray,
    cosine_distance_threshold: float,
) -> np.ndarray:

    # AgglomerativeClustering requires at least 2 samples
    if len(vectors) == 1:
        return np.array([0])

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=cosine_distance_threshold,
        compute_full_tree=True,
    )

    return clustering.fit_predict(vectors)


def process_language(
    usages_file: Path,
    output_file: Path,
    model: WordTransformer,
    threshold: float,
) -> None:

    word2data = {}

    # Load usages
    with open(usages_file, encoding="utf-8") as f:
        for line in f:
            line = json.loads(line)

            word = line["word"]

            if word not in word2data:
                word2data[word] = {}

            word2data[word][line["sentence_id"]] = {
                "text": line["text"],
                "start": int(line["start"]),
                "end": int(line["end"]),
            }

    word2labels = {}

    # Generate embeddings and cluster usages
    for word in word2data:

        word2labels[word] = {}

        ids = list(word2data[word].keys())

        examples = [
            InputExample(
                texts=word2data[word][k]["text"],
                positions=[
                    word2data[word][k]["start"],
                    word2data[word][k]["end"],
                ],
            )
            for k in ids
        ]

        vectors = model.encode(examples)

        labels = cluster_vectors(vectors, threshold)

        for i, sentence_id in enumerate(ids):
            word2labels[word][sentence_id] = int(labels[i])

    # Save predictions
    with open(output_file, "w", encoding="utf-8") as f:
        for word in word2data:
            for sentence_id in word2data[word]:

                prediction = {
                    "word": word,
                    "sentence_id": sentence_id,
                    "label": [word2labels[word][sentence_id]],
                }

                f.write(json.dumps(prediction, ensure_ascii=False) + "\n")


def main() -> None:

    parser = argparse.ArgumentParser(
        description="XL-LEXEME Baseline for Subtask 1 (Multilingual)"
    )

    parser.add_argument(
        "--input_folder",
        type=Path,
        required=True,
        help="Root folder containing language subfolders",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.32,
        help="Clustering threshold",
    )

    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("xl-lexeme.zip"),
        help="Output ZIP archive path",
    )

    args = parser.parse_args()

    model = WordTransformer("pierluigic/xl-lexeme", device="cuda")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(
        args.output_path, "w", zipfile.ZIP_DEFLATED
    ) as zipf:

        for language_folder in sorted(args.input_folder.iterdir()):

            if not language_folder.is_dir():
                continue

            language = language_folder.name
            usages_file = language_folder / "usages.jsonl"

            if not usages_file.exists():
                print(f"Skipping {language}: usages.jsonl not found")
                continue

            print(f"Processing {language}...")

            word2data = {}

            with open(usages_file, encoding="utf-8") as f:
                for line in f:
                    line = json.loads(line)
                    word = line["word"]

                    if word not in word2data:
                        word2data[word] = {}

                    word2data[word][line["sentence_id"]] = {
                        "text": line["text"],
                        "start": int(line["start"]),
                        "end": int(line["end"]),
                    }

            predictions = []

            for word, usages in word2data.items():

                ids = list(usages.keys())

                examples = [
                    InputExample(
                        texts=usages[k]["text"],
                        positions=[
                            usages[k]["start"],
                            usages[k]["end"],
                        ],
                    )
                    for k in ids
                ]

                vectors = model.encode(examples)

                labels = (
                    cluster_vectors(vectors, args.threshold)
                    if len(vectors) > 1
                    else np.array([0])
                )

                for sentence_id, label in zip(ids, labels):
                    predictions.append(
                        json.dumps(
                            {
                                "word": word,
                                "sentence_id": sentence_id,
                                "label": [int(label)],
                            },
                            ensure_ascii=False,
                        )
                    )

            output_name = f"{language}_subtask1.jsonl"

            zipf.writestr(
                output_name,
                "\n".join(predictions) + "\n" if predictions else "",
            )

            print(f"Added {output_name} to archive")

    print(f"\nArchive saved to: {args.output_path}")


if __name__ == "__main__":
    main()