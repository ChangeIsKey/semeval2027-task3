# SemEval 2027 Task 3: Semantic Change Across Multiple Time Periods

This repository provides baseline systems and evaluation utilities for multilingual lexical semantic change across multiple time periods.

**Competition and data:** [Codabench](https://www.codabench.org/competitions/17510/). Consult the competition page for the official task description, data releases, participation rules, and submission deadlines.

## Tasks

| Subtask | Objective | Evaluation metric | Baseline |
| --- | --- | --- | --- |
| 1a | Cluster contextual word usages according to their senses | Extended B-cubed F-score (F-cubed) | XL-LEXEME |
| 1b | Estimate semantic change between pairs of time periods from sense distributions | Spearman correlation of Jensen–Shannon distances | XL-LEXEME |
| 2 | Determine whether a contextual usage matches a given sense definition | Macro F1 | Qwen3-8B |

The evaluation scripts support English (`EN`), Spanish (`ES`), Italian (`IT`), Dutch (`NL`), Russian (`RU`), and Swedish (`SV`). Subtasks 1a and 1b use the same submission file.

## Repository contents

| File | Description |
| --- | --- |
| `run_monosemy_baseline.py` | Single-cluster baseline assigning every usage of a word to cluster `[0]` |
| `run_xl_lexeme_baseline.py` | Contextual embeddings, sense clustering, and optional development-set threshold optimization |
| `qwen3_subtask2.py` | Logit-based binary classification with Qwen3-8B |
| `evaluation.py` | Local evaluation of submission and gold ZIP archives (use the updated ZIP-compatible version) |
| `evaluation_utils.py` | Label loading and semantic change evaluation utilities |

## Installation

```bash
git clone https://github.com/ChangeIsKey/semeval2027-task3.git
cd semeval2027-task3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy scikit-learn bcubed matplotlib tqdm
python -m pip install torch transformers accelerate
python -m pip install 'sentence-transformers==3.4.1'
python -m pip install git+https://github.com/pierluigic/xl-lexeme.git
```

Install a PyTorch build compatible with your CUDA environment if using a GPU. XL-LEXEME explicitly uses CUDA; Qwen3-8B uses automatic device placement and requires sufficient memory. The Transformers version must support Qwen3 and the `logits_to_keep` forward argument. These installation commands are a starting point, not a tested dependency lockfile. Model weights are downloaded on first use unless already cached.

## Data format

The baselines read ZIP archives directly. Each language has its own directory. An optional enclosing directory is supported.

```text
input.zip
├── EN/
│   ├── usages.jsonl
│   └── definitions.jsonl  # required for Subtask 2 only
├── ES/
│   └── ...
└── SV/
    └── ...
```

Use the appropriate input archive from Codabench for the subtask and phase. A release containing only usages is sufficient for XL-LEXEME but not for Qwen.

Each JSONL file contains one JSON object per line, encoded in UTF-8. The following are illustrative minimum fields consumed by the baselines (retain all additional fields supplied in the official data).

**`usages.jsonl`** (XL-LEXEME also requires target offsets):

```json
{"word":"bank","sentence_id":"example_1","text":"She sat on the bank.","start":15,"end":19}
```

**`definitions.jsonl`** (Subtask 2):

```json
{"word":"bank","definition":"The land alongside a river."}
```

The Qwen baseline expects one definition per target word and unique `(word, sentence_id)` usage pairs.


## Baseline: Single-Cluster (Subtasks 1a)

This baseline assigns all contextual usages of each target word to a single sense cluster, `[0]`. It does not estimate sense frequencies, train a model, or require a GPU. Since the predicted sense distribution is constant across time periods, predicted Jensen–Shannon distances are zero.

The baseline reads only `word` and `sentence_id` from each language-specific `usages.jsonl` file in the input ZIP. 

```text
test_input.zip
├── EN/
│   └── usages.jsonl
├── ES/
│   └── usages.jsonl
└── SV/
    └── usages.jsonl
```

```bash
python run_monosemy_baseline.py \
    --input_zip test_input.zip \
    --output_path monosemy.zip
```

| Argument | Default | Description |
| --- | --- | --- |
| `--input_zip` | Required | Input ZIP containing language-specific `usages.jsonl` files |
| `--output_path` | `mfs.zip` | Output submission archive |

The output contains one `<LANG>_subtask1.jsonl` file per language at the archive root. Each prediction has the following format:

```json
{"word":"bank","sentence_id":"example_1","label":[0]}
```


## Baseline: XL-LEXEME (Subtasks 1a and 1b)

The baseline encodes each target occurrence using [XL-LEXEME](https://github.com/pierluigic/xl-lexeme), then clusters usages independently for each word using average-linkage agglomerative clustering with cosine distance.

### Fixed threshold

```bash
python run_xl_lexeme_baseline.py \
    --input_path test_input.zip \
    --output_path xl-lexeme.zip \
    --threshold 0.5
```


### Development-set optimization

The development ZIP must contain Swedish usages and gold sense labels:

```text
dev.zip
└── SV/
    ├── usages.jsonl
    └── subtask1.jsonl
```

```bash
python run_xl_lexeme_baseline.py \
    --input_path test_input.zip \
    --dev_path dev.zip \
    --output_path xl-lexeme.zip \
    --threshold_min 0.05 \
    --threshold_max 0.80 \
    --threshold_step 0.01 \
    --plot_path threshold_optimization.png
```

Development embeddings are computed once. The threshold maximizing macro F-cubed across Swedish development words is applied to all test languages. Providing `--dev_path` overrides the fixed threshold. Omit it to use `--threshold` directly.

## Baseline: Qwen3-8B (Subtask 2)

The baseline prompts [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) to decide whether a word usage expresses the supplied definition. Thinking mode is disabled. Next-token logits for single-token YES and NO variants are aggregated and normalized over the two classes. A usage receives label `1` when the normalized YES probability meets or exceeds the threshold, and `0` otherwise.

```bash
python qwen3_subtask2.py \
    --input_zip test_input.zip \
    --output_path qwen.zip \
    --batch_size 16 \
    --threshold 0.5
```

| Argument | Default | Description |
| --- | --- | --- |
| `--input_zip` | Required | Input ZIP with usages and definitions |
| `--output_path` | `qwen3-subtask2.zip` | Output archive |
| `--batch_size` | `16` | Inference batch size |
| `--threshold` | `0.5` | YES probability cutoff |
| `--model_name` | `Qwen/Qwen3-8B` | Model identifier or local model path |

Reduce the batch size if GPU memory is insufficient. If the script is saved locally as `run_llm_baseline.py`, use that filename instead.

**Important:** verify that the input contains `definitions.jsonl` for each intended language. The current baseline skips languages with missing files and can produce an empty archive if none are processed.

## Submission format

Predictions are stored in a ZIP archive with JSONL files at its root:

```text
submission.zip
├── EN_subtask1.jsonl
├── EN_subtask2.jsonl
├── SV_subtask1.jsonl
└── SV_subtask2.jsonl
```

Include the files required for your chosen subtask(s) and languages according to the competition rules. Do not include an enclosing folder in the submission.

Subtask 1 predictions use a list of integer cluster identifiers:

```json
{"word":"bank","sentence_id":"example_1","label":[0]}
```

Subtask 2 predictions use a binary integer:

```json
{"word":"bank","sentence_id":"example_1","label":1}
```

Preserve the original word and sentence identifiers. The evaluator derives Subtask 1b scores from Subtask 1 sense assignments; no separate Subtask 1b prediction file is needed.

Before uploading, check archive integrity and contents:

```bash
unzip -t xl-lexeme.zip
unzip -Z1 xl-lexeme.zip
unzip -t qwen.zip
unzip -Z1 qwen.zip
```

Submit the appropriate prediction archive through [Codabench](https://www.codabench.org/competitions/17510/).

## Local evaluation

Use the evaluation script with a submission ZIP and a gold ZIP. Keep `evaluation_utils.py` alongside the evaluator.

```text
gold.zip
├── EN/
│   ├── subtask1.jsonl
│   └── subtask2.jsonl
└── SV/
    └── ...
```

```bash
python evaluation.py xl-lexeme.zip gold.zip -o xl_lexeme_results.json
python evaluation.py qwen.zip gold.zip -o qwen_results.json
```

The evaluator reports per-language scores and averages across evaluated languages, together with errors and logs. Subtask 1a precision, recall and F-cubed are macro-averaged across words. Subtask 1b uses Spearman correlation between gold and predicted Jensen–Shannon distances, filtering gold time-period pairs with fewer than 10 instances in either period. Subtask 2 computes macro F1 per word and averages across words.

Check the `errors` and `logs` fields before interpreting results. The presence of an output JSON file does not by itself guarantee successful evaluation of every language.

## Troubleshooting

- **Missing definitions:** use the input release containing `definitions.jsonl` for Subtask 2.
- **Empty ZIP:** inspect the language-processing summary and archive contents; zero processed languages means no predictions were generated.
- **Invalid ZIP:** check that inference completed and that the job was not interrupted while writing the archive.
- **CUDA out of memory:** reduce Qwen's batch size or use a GPU with more available memory.
- **Unexpected threshold:** remove `--dev_path` when running XL-LEXEME with a fixed threshold.
- **Missing gold labels:** check the archive's language directories, filenames, and dataset split.

## Questions and issues

For questions about the task, refer to the [competition page](https://www.codabench.org/competitions/17510/). For issues with the baseline or evaluation code, open an issue in the [GitHub repository](https://github.com/ChangeIsKey/semeval2027-task3/issues) and include the command, error message, and relevant environment details.
