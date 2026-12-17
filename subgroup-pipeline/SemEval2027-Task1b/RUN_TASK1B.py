"""Run official scoring plus optional diagnostic comparison for both models.

Uses the latest sibling Task 1a outputs, so rerunning Task 1a updates the next
Task 1b evaluation automatically. If that sibling folder does not exist, uses
the bundled inputs instead. Any missing fresh output stops the run explicitly.
"""
from pathlib import Path
import json
import math
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'src'))
from task1b.official_scoring import score_official
from task1b.pipeline import run_task1b

RUN_DIAGNOSTICS = True
task1a = root.parent / 'SemEval2027-Task1a'
for model, folder in [('XL_LEXEME', 'local_prediction'),
                      ('XLM_RoBERTa', 'local_prediction_XLM_RoBERTa')]:
    predictions = (task1a / 'results' / folder / 'SV_subtask1.jsonl'
                   if task1a.is_dir() else root / 'inputs' / model / 'SV_subtask1.jsonl')
    gold = root / 'data/SV/subtask1.jsonl'
    out = root / 'results' / model
    print(f'\n{model} — scoring {predictions}', flush=True)
    official = score_official(predictions, gold, out)
    print('OFFICIAL RESULTS:', json.dumps(official['results'], indent=2), flush=True)
    if RUN_DIAGNOSTICS:
        diagnostic = run_task1b(root / 'data/SV/usages.jsonl', predictions,
                                out / 'diagnostics', gold_path=gold)
        score = official['results']['subtask1b']['SV']
        comparison = {
            'official_spearman': score,
            'diagnostic_spearman': diagnostic['diagnostic_spearman_score'],
            'agreement_within_1e_10': math.isclose(
                score, diagnostic['diagnostic_spearman_score'], abs_tol=1e-10),
            'reporting_source': 'official_scores.json',
        }
        (out / 'diagnostic_comparison.json').write_text(json.dumps(comparison, indent=2))
        print('Diagnostic comparison:', json.dumps(comparison), flush=True)
