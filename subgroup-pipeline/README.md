# SemEval 2027 Task 3 · Subgroup pipeline

This directory contains the Swedish development launchers for Subtask 1a (XL-LEXEME and XLM-RoBERTa), the Subtask 1b pipeline, and unit tests that generate synthetic fixtures. Datasets, gold labels, predictions, submission archives, notebook outputs, and weights are not included. Get task inputs from the [official competition](https://www.codabench.org/competitions/17510/).

## Run locally

Use Python 3.10+ and install the Subtask 1b requirements. Subtask 1a also needs PyTorch, Transformers, sentence-transformers, and tqdm.

```sh
python -m pip install -r SemEval2027-Task1b/requirements.txt
python -m pip install torch transformers sentence-transformers tqdm
git clone https://github.com/pierluigic/xl-lexeme.git SemEval2027-Task1a/xl-lexeme
mkdir -p SemEval2027-Task1b/official
curl -fLS https://raw.githubusercontent.com/ChangeIsKey/semeval2027-task3/9f5b5b439f51d3ba1bc60e9f554eeb955a895a79/evaluation.py -o SemEval2027-Task1b/official/evaluation.py
curl -fLS https://raw.githubusercontent.com/ChangeIsKey/semeval2027-task3/9f5b5b439f51d3ba1bc60e9f554eeb955a895a79/evaluation_utils.py -o SemEval2027-Task1b/official/evaluation_utils.py
```

Place the development usages in `SemEval2027-Task1a/data/dev/SV/usages.jsonl`. For Subtask 1b development scoring, place the official usages and gold labels in `SemEval2027-Task1b/data/SV/` as `usages.jsonl` and `subtask1.jsonl`. Keep those files local.

```sh
python SemEval2027-Task1a/RUN_TASK1A.py
python SemEval2027-Task1b/RUN_TASK1B.py
PYTHONPATH=SemEval2027-Task1b/src python -m unittest discover -s SemEval2027-Task1b/tests -v
```

The Task 1b launcher reads the Task 1a predictions from the sibling directory. Use the resulting `official_scores.json` for reported metrics. The organizers' scorer is a dependency, not subgroup code; the two pinned source files above match the local scorer used for the documented Swedish development experiments. Do not upload gold labels.
