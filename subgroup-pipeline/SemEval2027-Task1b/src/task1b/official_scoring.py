"""Package predictions and invoke the unmodified organizers' ZIP evaluator."""
from pathlib import Path
import json
import subprocess
import sys
import zipfile


def score_official(predictions: Path, gold: Path, output_dir: Path,
                   language: str = 'SV') -> dict:
    scorer = Path(__file__).resolve().parents[2] / 'official' / 'evaluation.py'
    if not scorer.is_file():
        raise FileNotFoundError(f'Official evaluator is missing: {scorer}')
    output_dir.mkdir(parents=True, exist_ok=True)
    submission_zip = output_dir / 'scored_submission.zip'
    gold_zip = output_dir / 'development_gold.zip'
    with zipfile.ZipFile(submission_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(predictions, arcname=f'{language}_subtask1.jsonl')
    with zipfile.ZipFile(gold_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(gold, arcname=f'{language}/subtask1.jsonl')
    report_path = output_dir / 'official_scores.json'
    completed = subprocess.run(
        [sys.executable, str(scorer), str(submission_zip), str(gold_zip),
         '-o', str(report_path)], capture_output=True, text=True)
    (output_dir / 'official_scorer.log').write_text(
        completed.stdout + completed.stderr, encoding='utf-8')
    if completed.returncode:
        raise RuntimeError(f'Official scoring failed. See {output_dir / "official_scorer.log"}')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('errors'):
        raise ValueError(f'Official evaluation errors: {report["errors"]}')
    if language not in report['results']['subtask1b']:
        raise ValueError(f'Official evaluator did not score {language}')
    return report
