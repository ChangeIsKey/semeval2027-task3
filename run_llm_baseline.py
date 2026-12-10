import argparse
import json
import zipfile

from pathlib import Path
from transformers import pipeline


def sense_matches_batch(examples, pipe, allowed_token_ids, batch_size=16):
    """
    Perform batched YES/NO classification using constrained generation.
    """

    if not examples:
        return []

    messages_batch = [
        [{
            "role": "user",
            "content": f"""Does the meaning of "{word}" in the sentence match the definition?

Sentence: {sentence}
Definition: {definition}

Answer YES or NO."""
        }]
        for word, sentence, definition in examples
    ]

    outputs = pipe(
        messages_batch,
        batch_size=batch_size,
        max_new_tokens=1,
        do_sample=False,
        return_full_text=False,
        prefix_allowed_tokens_fn=lambda batch_id, input_ids: allowed_token_ids,
    )

    answers = []

    for output in outputs:
        generated_text = output[0]["generated_text"]

        if isinstance(generated_text, str):
            answer = generated_text
        else:
            answer = generated_text[-1]["content"]

        answers.append(answer.strip().upper())

    return answers


def process_language(
    usages_file: Path,
    definition_file: Path,
    pipe,
    allowed_token_ids,
    batch_size=16,
):
    """
    Process one language and return predictions as a JSONL string.
    """

    word2data = {}

    # Load usages
    with open(usages_file, encoding="utf-8") as f:
        for line in f:
            example = json.loads(line)

            word = example["word"]

            if word not in word2data:
                word2data[word] = {}

            word2data[word][example["sentence_id"]] = {
                "text": example["text"]
            }

    # Load definitions
    word2definition = {}

    with open(definition_file, encoding="utf-8") as f:
        for line in f:
            example = json.loads(line)

            word = example["word"]
            word2definition[word] = example["definition"]

    # Prepare examples
    examples = []

    for word, usages in word2data.items():

        if word not in word2definition:
            raise ValueError(
                f"Definition missing for word: {word}"
            )

        definition = word2definition[word]

        for sentence_id, usage in usages.items():

            examples.append(
                (
                    word,
                    sentence_id,
                    usage["text"],
                    definition,
                )
            )

    print(f"  Number of examples: {len(examples)}")

    # Prepare model inputs
    model_inputs = [
        (word, sentence, definition)
        for word, sentence_id, sentence, definition in examples
    ]

    # Run batched inference
    answers = sense_matches_batch(
        model_inputs,
        pipe,
        allowed_token_ids,
        batch_size=batch_size,
    )

    # Generate predictions
    predictions = []

    for (word, sentence_id, sentence, definition), answer in zip(
        examples, answers
    ):

        if answer == "YES":
            label = 1

        elif answer == "NO":
            label = 0

        else:
            raise ValueError(
                f"Unsupported model answer: {answer!r}"
            )

        predictions.append(
            json.dumps(
                {
                    "word": word,
                    "sentence_id": sentence_id,
                    "label": label,
                },
                ensure_ascii=False,
            )
        )

    return "\n".join(predictions) + "\n" if predictions else ""


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "SemEval Task 7: Semantic Change Across Multiple Time Points. "
            "Instructed LLM Baseline for Subtask 2 (Multilingual)."
        )
    )

    parser.add_argument(
        "--input_folder",
        type=Path,
        required=True,
        help="Root folder containing language subfolders",
    )

    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("llama3-subtask2.zip"),
        help="Output ZIP archive path",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Inference batch size (default: 16)",
    )

    args = parser.parse_args()

    # Create output directory if necessary
    args.output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # Load model once
    # --------------------------------------------------

    print("Loading Llama-3-8B-Instruct...")

    pipe = pipeline(
        "text-generation",
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        device_map="auto",
    )

    # Enable batching
    pipe.tokenizer.pad_token = pipe.tokenizer.eos_token
    pipe.tokenizer.padding_side = "left"

    # Remove unused sampling parameters
    pipe.model.generation_config.temperature = None
    pipe.model.generation_config.top_p = None

    tokenizer = pipe.tokenizer

    # --------------------------------------------------
    # Configure constrained YES/NO generation
    # --------------------------------------------------

    yes_tokens = tokenizer.encode(
        "YES",
        add_special_tokens=False,
    )

    no_tokens = tokenizer.encode(
        "NO",
        add_special_tokens=False,
    )

    assert len(yes_tokens) == 1, (
        f"YES is not a single token: {yes_tokens}"
    )

    assert len(no_tokens) == 1, (
        f"NO is not a single token: {no_tokens}"
    )

    allowed_token_ids = [
        yes_tokens[0],
        no_tokens[0],
    ]

    print("Model loaded successfully.")
    print(f"YES token ID: {yes_tokens[0]}")
    print(f"NO token ID: {no_tokens[0]}")

    # --------------------------------------------------
    # Process languages and create ZIP
    # --------------------------------------------------

    processed_languages = []

    with zipfile.ZipFile(
        args.output_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zipf:

        for language_folder in sorted(
            args.input_folder.iterdir()
        ):

            if not language_folder.is_dir():
                continue

            language = language_folder.name

            usages_file = (
                language_folder / "usages.jsonl"
            )

            definition_file = (
                language_folder / "definitions.jsonl"
            )

            if not usages_file.exists():
                print(
                    f"Skipping {language}: "
                    "usages.jsonl not found"
                )
                continue

            if not definition_file.exists():
                print(
                    f"Skipping {language}: "
                    "definitions.jsonl not found"
                )
                continue

            print(f"\nProcessing language: {language}")

            predictions = process_language(
                usages_file=usages_file,
                definition_file=definition_file,
                pipe=pipe,
                allowed_token_ids=allowed_token_ids,
                batch_size=args.batch_size,
            )

            output_name = (
                f"{language}_subtask2.jsonl"
            )

            # Write directly into ZIP
            zipf.writestr(
                output_name,
                predictions,
            )

            processed_languages.append(language)

            print(
                f"Added {output_name} to archive"
            )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print("\nProcessing completed.")
    print(f"Languages: {', '.join(processed_languages)}")
    print(f"Total languages: {len(processed_languages)}")
    print(f"Archive saved to: {args.output_path}")


if __name__ == "__main__":
    main()