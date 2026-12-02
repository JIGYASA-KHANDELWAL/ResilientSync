from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import torch
from torch import nn
from semantic_engine import embeddings
from urgency_dataset import LABELS, dataset

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'models'/'urgency.pt'

class UrgencyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
    def forward(self,x):
        return self.net(x)

def features(texts, encoder=embeddings):
    x=np.asarray(encoder(texts),dtype=np.float32)
    if x.shape != (len(texts),384) or not np.isfinite(x).all():
        raise ValueError('Expected finite 384-dimensional embeddings')
    return torch.from_numpy(x)

def train(encoder=embeddings, path=MODEL_PATH, epochs=40, report_path=None):
    from sklearn.metrics import classification_report, confusion_matrix
    torch.manual_seed(42)
    torch.set_num_threads(2)
    splits={}
    for split in ('train','validation','test'):
        rows=dataset(split)
        splits[split]=(features([r[0] for r in rows],encoder),torch.tensor([r[1] for r in rows]))
    x,y=splits['train']; vx,vy=splits['validation']
    model=UrgencyMLP(); opt=torch.optim.Adam(model.parameters(),lr=.001); loss_fn=nn.CrossEntropyLoss()
    best=float('inf'); best_state=None; history=[]
    for epoch in range(epochs):
        model.train(); total=0
        for idx in torch.randperm(len(y)).split(32):
            opt.zero_grad(); loss=loss_fn(model(x[idx]),y[idx]); loss.backward(); opt.step(); total+=loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            logits=model(vx); vl=loss_fn(logits,vy).item(); acc=(logits.argmax(1)==vy).float().mean().item()
        history.append(dict(epoch=epoch+1,train_loss=total/len(y),validation_loss=vl,validation_accuracy=acc))
        if vl<best:
            best=vl; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        print(f'Epoch {epoch+1}: loss={total/len(y):.4f} val_loss={vl:.4f} val_acc={acc:.3f}')
    model.load_state_dict(best_state); model.eval()
    tx,ty=splits['test']
    with torch.no_grad(): pred=model(tx).argmax(1).numpy()
    report={'split_sizes':{k:len(v[1]) for k,v in splits.items()},'history':history,'test_report':classification_report(ty.numpy(),pred,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(ty.numpy(),pred,labels=[0,1,2]).tolist()}
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); torch.save(best_state,tmp); tmp.replace(path); load_classifier.cache_clear()
    if report_path is not None:
        p=Path(report_path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(report,indent=2))
    return report

@lru_cache(maxsize=2)
def load_classifier(path=MODEL_PATH):
    model=UrgencyMLP(); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); model.eval(); return model

def predict_urgency(texts, encoder=embeddings, model=None):
    if not texts: return []
    model=load_classifier() if model is None else model
    model.eval()
    with torch.no_grad(): probs=model(features(texts,encoder)).softmax(1).tolist()
    return [{'urgency':LABELS[max(range(3),key=lambda i:p[i])], 'probabilities':dict(zip(LABELS,p)),'urgency_score':p[2]+.5*p[1]} for p in probs]

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--train',action='store_true'); args=parser.parse_args()
    if args.train:
        report=train(report_path=ROOT/'results'/'urgency_evaluation.json'); print(json.dumps(report['test_report'],indent=2)); print('Confusion matrix:',report['confusion_matrix']); print('MODEL SAVED')
    else:
        print(predict_urgency(['Patient stopped breathing','Daily report filed']))
