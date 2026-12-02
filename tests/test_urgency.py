import numpy as np
import pytest
import torch
from urgency_dataset import dataset, SCENARIOS
from priority_model import UrgencyMLP, features, predict_urgency, train, load_classifier

def fake(texts): return np.ones((len(texts),384),dtype=np.float32)

def test_shape(): assert UrgencyMLP()(torch.zeros(2,384)).shape==(2,3)
def test_parameters(): assert sum(p.numel() for p in UrgencyMLP().parameters())==57731
def test_splits():
    sets=[set(sum(v,[])) for v in SCENARIOS.values()]
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
def test_balance():
    for s in SCENARIOS:
        labels=[y for _,y in dataset(s)]; assert labels.count(0)==labels.count(1)==labels.count(2)
def test_bad_shape():
    with pytest.raises(ValueError): features(['x'],lambda t:np.zeros((1,3)))
def test_empty(): assert predict_urgency([])==[]
def test_probabilities():
    p=predict_urgency(['x'],fake,UrgencyMLP())[0]; assert sum(p['probabilities'].values())==pytest.approx(1); assert 0<=p['urgency_score']<=1
def test_training_roundtrip(tmp_path):
    path=tmp_path/'model.pt'; report=train(fake,path,epochs=2,report_path=tmp_path/'report.json'); assert len(report['history'])==2; assert path.exists(); assert len(predict_urgency(['x'],fake,load_classifier(path)))==1
