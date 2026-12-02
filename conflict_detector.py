from pathlib import Path
from functools import lru_cache
from itertools import combinations
import numpy as np

MODEL_ID = 'cross-encoder/nli-deberta-v3-small'
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'nli'

@lru_cache(maxsize=1)
def load_model():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if not (MODEL_PATH / 'config.json').exists():
        raise RuntimeError('Run python conflict_detector.py --download first')
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH), local_files_only=True).eval()
    return tokenizer, model

def contradiction_scores(pairs):
    import torch
    if not pairs:
        return []
    tokenizer, model = load_model()
    labels = {str(v).lower(): int(k) for k,v in model.config.id2label.items()}
    if 'contradiction' not in labels:
        raise ValueError(f'Unexpected NLI labels: {labels}')
    scores = []
    for start in range(0,len(pairs),16):
        batch = pairs[start:start+16]
        inputs = tokenizer([a for a,b in batch], [b for a,b in batch], padding=True, truncation=True, max_length=256, return_tensors='pt')
        with torch.inference_mode():
            scores.extend(model(**inputs).logits.softmax(dim=-1)[:,labels['contradiction']].tolist())
    return scores

def find_conflicts(records, threshold=0.8, scorer=None):
    from semantic_engine import normalize
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1')
    scorer = contradiction_scores if scorer is None else scorer
    pairs = [(a,b) for a,b in combinations(records,2) if a['record_id'] != b['record_id'] and all(normalize(a[k]) == normalize(b[k]) for k in ('category','location'))]
    if not pairs:
        return []
    texts = [(a['description'],b['description']) for a,b in pairs]
    scores = np.asarray(scorer(texts + [(b,a) for a,b in texts]),dtype=float)
    if scores.shape != (2*len(pairs),) or not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any():
        raise ValueError('Invalid NLI scores')
    result = []
    for i,(a,b) in enumerate(pairs):
        score = float(max(scores[i],scores[i+len(pairs)]))
        if score >= threshold:
            result.append(dict(record_a=a['record_id'],record_b=b['record_id'],description_a=a['description'],description_b=b['description'],contradiction=score))
    return sorted(result,key=lambda r:(-r['contradiction'],r['record_a'],r['record_b']))

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--download',action='store_true'); args=p.parse_args()
    if args.download:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        MODEL_PATH.mkdir(parents=True,exist_ok=True)
        AutoTokenizer.from_pretrained(MODEL_ID).save_pretrained(str(MODEL_PATH))
        AutoModelForSequenceClassification.from_pretrained(MODEL_ID).save_pretrained(str(MODEL_PATH))
    pairs=[('The bridge is safe.','The bridge is unsafe.'),('The bridge is safe.','The bridge is safe.')]
    print('Contradiction scores:',contradiction_scores(pairs))
    print('NLI INFERENCE CHECK PASSED')
