from conflict_detector import contradiction_scores
from sklearn.metrics import precision_recall_fscore_support
pairs=[('The bridge is safe.','The bridge is unsafe.',1),('The camp has water.','The camp has no water.',1),('The road is open.','The road is closed.',1),('The patient is conscious.','The patient is unconscious.',1),('The camp has water.','Water is available at the camp.',0),('The road is open.','The road is paved.',0),('The patient is conscious.','The patient has a broken arm.',0),('The bridge is safe.','The bridge is made of steel.',0)]
texts=[(a,b) for a,b,y in pairs]; scores=contradiction_scores(texts+[(b,a) for a,b in texts]); scores=[max(a,b) for a,b in zip(scores[:len(texts)],scores[len(texts):])]
for (a,b,y),s in zip(pairs,scores): print(f'{s:.4f} label={y}: {a} | {b}')
for t in (.5,.65,.8,.9):
    p,r,f,_=precision_recall_fscore_support([y for a,b,y in pairs],[int(s>=t) for s in scores],average='binary',zero_division=0)
    print(f'threshold={t} precision={p:.3f} recall={r:.3f} F1={f:.3f}')
