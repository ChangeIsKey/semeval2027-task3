import argparse
import io
import json
import zipfile

from pathlib import Path, PurePosixPath


def process_language(
    input_zip: zipfile.ZipFile,
    input_file: str,
) -> str:

    predictions = []

    with io.TextIOWrapper(
        input_zip.open(input_file),
        encoding="utf-8",
    ) as f:

        for line in f:

            if not line.strip():
                continue

            example = json.loads(line)

            prediction = {
                "word": example["word"],
                "sentence_id": example["sentence_id"],
                "label": [0],
            }

            predictions.append(
                json.dumps(
                    prediction,
                    ensure_ascii=False,
                )
            )

    return "\n".join(predictions) + "\n" if predictions else ""


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Single-Cluster Baseline for Subtask 1"
    )

    parser.add_argument(
        "--input_zip",
        type=Path,
        required=True,
        help="Gold ZIP archive containing language subfolders",
    )

    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("mfs.zip"),
        help="Output ZIP archive path",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # Validate input and output paths
    # --------------------------------------------------

    if not args.input_zip.is_file():
        parser.error(
            f"Input ZIP not found: {args.input_zip}"
        )

    if not zipfile.is_zipfile(args.input_zip):
        parser.error(
            f"Invalid ZIP archive: {args.input_zip}"
        )

    if args.input_zip.resolve() == args.output_path.resolve():
        parser.error(
            "Input and output ZIP paths must be different."
        )

    args.output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_languages = []

    # --------------------------------------------------
    # Open gold ZIP archive
    # --------------------------------------------------

    with zipfile.ZipFile(args.input_zip, "r") as input_zip:

        language_files = {}

        for info in input_zip.infolist():

            if info.is_dir():
                continue

            path = PurePosixPath(info.filename)

            if "__MACOSX" in path.parts:
                continue

            if path.name != "subtask1.jsonl":
                continue

            if path.parent == PurePosixPath("."):
                continue

            language = path.parent.name

            if language in language_files:
                raise ValueError(
                    f"Duplicate subtask1.jsonl for {language}"
                )

            language_files[language] = info.filename

        if not language_files:
            raise ValueError(
                "No language-specific subtask1.jsonl files "
                "found in the input ZIP archive."
            )

        print(
            f"Found {len(language_files)} languages: "
            f"{', '.join(sorted(language_files))}"
        )

        # --------------------------------------------------
        # Generate predictions and create output ZIP
        # --------------------------------------------------

        with zipfile.ZipFile(
            args.output_path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as output_zip:

            for language, input_file in sorted(
                language_files.items()
            ):

                print(f"\nProcessing {language}...")

                predictions = process_language(
                    input_zip=input_zip,
                    input_file=input_file,
                )

                output_name = (
                    f"{language}_subtask1.jsonl"
                )

                output_zip.writestr(
                    output_name,
                    predictions,
                )

                processed_languages.append(language)

                print(
                    f"Added {output_name} to archive"
                )

    # --------------------------------------------------
    # Validate output archive
    # --------------------------------------------------

    with zipfile.ZipFile(args.output_path, "r") as output_zip:

        corrupted_file = output_zip.testzip()

        if corrupted_file is not None:
            raise RuntimeError(
                f"Corrupted output file: {corrupted_file}"
            )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print("\nProcessing completed.")

    print(
        f"Languages: {', '.join(processed_languages)}"
    )

    print(
        f"Total languages: {len(processed_languages)}"
    )

    print(
        f"Archive saved to: {args.output_path}"
    )


if __name__ == "__main__":
    main()