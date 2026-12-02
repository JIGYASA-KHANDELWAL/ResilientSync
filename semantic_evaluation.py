from semantic_engine import embeddings
from sklearn.metrics import precision_recall_fscore_support
import numpy as np
# Illustrative hand-labelled pairs, not a representative benchmark.
PAIRS = [
('Two injured people need help at the gate','A pair of injured individuals require assistance at the gate',1),
('Water stock is exhausted','No drinking water remains',1),
('Shelter has space for twenty people','Accommodation available for twenty persons',1),
('Oxygen cylinders are needed urgently','Urgent request for oxygen cylinders',1),
('Water stock is exhausted','Water stock has been replenished',0),
('Two injured people at the gate','Two volunteers at the gate',0),
('Shelter has space for twenty people','Shelter is full',0),
('Oxygen cylinders are needed urgently','Daily attendance report completed',0),
]
if __name__ == '__main__':
    v=embeddings([t for a,b,y in PAIRS for t in (a,b)])
    scores=np.sum(v[::2]*v[1::2],axis=1)
    labels=[y for a,b,y in PAIRS]
    for (a,b,y),s in zip(PAIRS,scores): print(f'{s:.3f} label={y}: {a} | {b}')
    for threshold in (0.65,0.75,0.8,0.85,0.9):
        p,r,f,_=precision_recall_fscore_support(labels,scores>=threshold,average='binary',zero_division=0)
        print(f'threshold={threshold:.2f} precision={p:.3f} recall={r:.3f} F1={f:.3f}')
