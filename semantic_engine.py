from pathlib import Path
from functools import lru_cache
from itertools import combinations
import numpy as np

MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2'
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'minilm'

@lru_cache(maxsize=1)
def load_model():
    from sentence_transformers import SentenceTransformer
    if not (MODEL_PATH / 'modules.json').is_file():
        raise RuntimeError('Model not installed. Run python semantic_engine.py --download')
    return SentenceTransformer(str(MODEL_PATH), device='cpu', local_files_only=True)

def embeddings(texts, model=None):
    model = load_model() if model is None else model
    values = np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=float)
    if values.ndim != 2 or len(values) != len(texts) or not np.isfinite(values).all():
        raise ValueError('Invalid embeddings')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError('Zero embedding')
    return values / norms

def normalize(value):
    return ' '.join(value.casefold().split())

def find_duplicates(records, threshold=0.8, model=None):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1')
    records = list(records)
    pairs = [(i,j) for i,j in combinations(range(len(records)),2)
             if records[i]['record_id'] != records[j]['record_id']
             and all(normalize(records[i][k]) == normalize(records[j][k]) for k in ('category','location'))]
    if not pairs:
        return []
    vectors = embeddings([r['description'] for r in records], model)
    results = []
    for i,j in pairs:
        score = float(np.clip(vectors[i] @ vectors[j], -1, 1))
        if score >= threshold:
            results.append({'record_a':records[i]['record_id'], 'record_b':records[j]['record_id'], 'description_a':records[i]['description'], 'description_b':records[j]['description'], 'similarity':score})
    return sorted(results, key=lambda r: (-r['similarity'],r['record_a'],r['record_b']))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download:
        from sentence_transformers import SentenceTransformer
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        SentenceTransformer(MODEL_ID, device='cpu').save(str(MODEL_PATH))
    v = embeddings(['Two injured people need help.', 'A pair of injured individuals require assistance.'])
    print('Embedding shape:', v.shape)
    print('Cosine similarity:', float(v[0] @ v[1]))
    assert v.shape == (2,384)
    print('MODEL CHECK PASSED')
