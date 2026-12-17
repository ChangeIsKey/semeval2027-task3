"""PyCharm launcher for XL-LEXEME and XLM-R. Run with no parameters.

Paths follow the Desktop Task 1a folder. Each model gets its own predictions,
embedding cache, report and ZIP. This script never tunes against gold labels.
Task 1b inputs are separate copies; copy these new predictions there to update
the Task 1b evaluation. XLM-R's first run downloads model weights.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import zipfile

import numpy as np


def target_window(tokenizer, row, max_length):
    """Tokenize fully, then select a bounded window retaining every target token."""
    encoded = tokenizer(row['text'], add_special_tokens=False,
                        truncation=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    offsets = encoded['offset_mapping']
    target = [i for i, (a, b) in enumerate(offsets)
              if b > a and a < row['end'] and b > row['start']]
    if not target:
        raise ValueError(f"No target tokens: {row['word']} {row['sentence_id']}")
    # XLM-R single-sequence format is <s> tokens </s>. Construct it directly:
    # Transformers 5 removed prepare_for_model from some tokenizer classes.
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError('XLM-R tokenizer must provide CLS and SEP token IDs')
    budget = max_length - 2
    first, end = target[0], target[-1] + 1
    if end - first > budget:
        raise ValueError('Target itself exceeds model context length')
    left = max(0, first - (budget - (end - first)) // 2)
    left = min(left, max(0, len(ids) - budget))
    selected = ids[left:left + budget]
    input_ids = [tokenizer.cls_token_id] + selected + [tokenizer.sep_token_id]
    prepared = {'input_ids': input_ids, 'attention_mask': [1] * len(input_ids)}
    positions = [i - left + 1 for i in target]
    if len(prepared['input_ids']) > max_length:
        raise ValueError('Prepared input exceeds model context length')
    return prepared, positions


def run_roberta(root, data, cache):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from tqdm.auto import tqdm
    from task1a_corrected import (read_jsonl, validate_usages, usage_fingerprint,
                                 validate_embeddings, predict, write_and_validate_predictions)

    model_name = 'FacebookAI/xlm-roberta-base'
    threshold = 0.05  # Existing Swedish baseline setting; no fresh gold tuning.
    out = root / 'results' / 'local_prediction_XLM_RoBERTa'
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(data / 'usages.jsonl')
    validate_usages(rows, data / 'usages.jsonl')
    identity = {'data_sha256': usage_fingerprint(rows), 'model': model_name,
                'method': 'target-token-mean-centered-window-v2', 'max_length': 512}
    emb_path = out / 'SV_target_embeddings.npy'
    meta_path = out / 'SV_embedding_metadata.json'
    if emb_path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == identity:
        embeddings = np.load(emb_path, allow_pickle=False)
        print('Reusing XLM-R embedding cache', flush=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, cache_dir=str(cache))
        if not tokenizer.is_fast:
            raise ValueError('XLM-R requires a fast tokenizer for character offsets')
        model = AutoModel.from_pretrained(model_name, cache_dir=str(cache))
        device = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu')
        model.to(device).eval()
        print(f'XLM-R device: {device}', flush=True)
        vectors = []
        for start in tqdm(range(0, len(rows), 8), desc='Encoding XLM-R batches'):
            examples = [target_window(tokenizer, row, 512) for row in rows[start:start+8]]
            batch = tokenizer.pad([x[0] for x in examples], padding=True, return_tensors='pt')
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
                for i, (_, positions) in enumerate(examples):
                    vectors.append(hidden[i, positions].mean(0).float().cpu().numpy())
        embeddings = np.stack(vectors)
        validate_embeddings(embeddings, emb_path)
        np.save(emb_path, embeddings, allow_pickle=False)
        meta_path.write_text(json.dumps(identity, indent=2))
    validate_embeddings(embeddings, emb_path)
    if len(embeddings) != len(rows):
        raise ValueError('Embedding cache row count mismatch')
    predictions = predict(rows, embeddings, threshold)
    output = out / 'SV_subtask1.jsonl'
    write_and_validate_predictions(output, predictions)
    with zipfile.ZipFile(out / 'submission.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(output, arcname=output.name)
    report(root, out, model_name, threshold)


def report(root, out, model, threshold):
    from task1a_corrected import read_jsonl
    rows = read_jsonl(out / 'SV_subtask1.jsonl')
    senses = {(row['word'], label) for row in rows for label in row['label']}
    result = {'model': model, 'threshold': threshold, 'usages': len(rows),
              'word_specific_clusters': len(senses), 'predictions': str(out / 'SV_subtask1.jsonl')}
    (out / 'run_report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    root = Path(__file__).resolve().parent
    data = root / 'data' / 'dev' / 'SV'
    xl_out = root / 'results' / 'local_prediction'
    cache = xl_out / 'model_cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('HF_HOME', str(cache))
    os.environ.setdefault('HUGGINGFACE_HUB_CACHE', str(cache / 'hub'))
    print('Running XL-LEXEME', flush=True)
    subprocess.run([sys.executable, str(root / 'task1a_corrected.py'),
                    '--data-root', str(data), '--output-dir', str(xl_out),
                    '--xl-lexeme-repo', str(root / 'xl-lexeme'),
                    '--languages', 'SV', '--threshold', '0.375'], check=True)
    report(root, xl_out, 'pierluigic/xl-lexeme', 0.375)
    print('Running XLM-RoBERTa', flush=True)
    run_roberta(root, data, cache)
    print('Both models completed. Outputs are in separate local_prediction folders.', flush=True)


if __name__ == '__main__':
    main()
