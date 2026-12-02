"""Read-only offline model and environment smoke check."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
import pyarrow as pa
import pandas as pd
import streamlit
import torch
from semantic_engine import embeddings
from priority_model import predict_urgency
from conflict_detector import contradiction_scores

def main():
    assert pa.Table.from_pandas(pd.DataFrame({'value':[1]})).num_rows==1
    texts=['The bridge is safe.','The bridge is unsafe.']
    assert embeddings(texts).shape==(2,384)
    predictions=predict_urgency(texts)
    assert len(predictions)==2 and all(0<=p['urgency_score']<=1 for p in predictions)
    scores=contradiction_scores([(texts[0],texts[1]),(texts[0],texts[0])])
    assert len(scores)==2 and all(np.isfinite(s) and 0<=s<=1 for s in scores)
    print('NumPy',np.__version__,'PyArrow',pa.__version__,'Torch',torch.__version__,'Streamlit',streamlit.__version__)
    print('Urgency:',predictions,'\nNLI:',scores)
    print('OFFLINE SMOKE CHECK PASSED (not an accuracy test)')
if __name__=='__main__': main()
