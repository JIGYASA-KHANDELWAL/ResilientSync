from benchmark import fixture,run_trial,ablation_score,POLICIES,SCENARIOS
import pytest

def test_fixture():
    ops,truth=fixture(0); assert len(ops['A'])==12 and len(ops['B'])==2 and sum(v[0] for v in truth.values())==5

def test_fifo_high():
    ops,t=fixture(0); r=run_trial(ops,t,'FIFO','High'); assert r['converged']==1 and r['critical_ratio']==1

def test_capacity():
    ops,t=fixture(0); r=run_trial(ops,t,'Fit-aware FIFO','Severe'); assert 0<=r['utilization']<=1 and r['bytes_sent']<=2000

def test_interruption():
    ops,t=fixture(0); r=run_trial(ops,t,'FIFO','Intermittent'); assert r['delivery_ratio']<=.5

def test_ablations():
    row=dict(urgency=.8,contradiction=.9,age=.5,redundancy=.2,bytes=800); assert ablation_score(row,8000,'No age')<ablation_score(row,8000,'ARCS'); assert ablation_score(row,8000,'No contradiction')<ablation_score(row,8000,'ARCS')

def test_ai_integration():
    import numpy as np
    ops,t=fixture(1); models=dict(urgency=lambda texts:[{'urgency_score':.8} for _ in texts],encoder=lambda texts:np.ones((len(texts),4)),nli=lambda pairs:[.5]*len(pairs))
    for p in POLICIES[3:]:
        r=run_trial(ops,t,p,'High',models); assert r['converged']==1
