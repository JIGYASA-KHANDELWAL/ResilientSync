import json
from datetime import datetime, timezone
from arcs import priority_score, rank_operations, scheduled_sync, rule_score
from network_simulator import NetworkConfig, operation_size

def op(i,text):
    return dict(operation_id=str(i),created_at='2026-01-01T00:00:00+00:00',payload=json.dumps(dict(record_id=str(i),category='Medical',location='Camp',description=text)))
def urgency(texts): return [dict(urgency_score=1. if 'urgent' in t else 0.) for t in texts]
def test_fifo():
    p=[op(1,'routine'),op(2,'urgent')]; assert rank_operations(p,[],'FIFO',1000)[0]==p
def test_rule(): assert rule_score('urgent rescue')>rule_score('attendance')
def test_urgency():
    p=[op(1,'routine'),op(2,'urgent')]; assert rank_operations(p,[],'Urgency-only',1000,urgency=urgency)[0]==p[::-1]
def test_size(): assert priority_score(1,0,0,0,100,1000)>priority_score(1,0,0,0,1000,1000)
def test_age(): assert priority_score(.5,0,1,0,512,1000)>priority_score(.5,0,0,0,512,1000)
def test_conflict():
    p=[op(1,'urgent')]; r=[dict(record_id='x',category='Medical',location='Camp',description='not urgent')]
    _,a=rank_operations(p,r,'ARCS',1000,urgency=urgency,encoder=lambda t:[[1,0]]*len(t),nli=lambda p:[.9,.8]); assert a[0]['contradiction']==.9 and a[0]['redundancy']<.11
class Device:
    def __init__(self,name,ops): self.device=name; self.ops=list(ops)
    def export_operations(self): return self.ops.copy()
    def list_records(self): return [json.loads(o['payload']) for o in self.ops]
    def receive(self,o): self.ops.append(o); return True

def test_budget_and_recovery():
    p=[op(1,'routine'),op(2,'urgent')]; a,b=Device('A',p),Device('B',[])
    result=scheduled_sync(a,b,NetworkConfig(operation_size(p[1])*8/1000+.00001,1),'Urgency-only',urgency=urgency)
    assert b.ops==[p[1]] and result['pending']==1 and result['bytes_sent']<=result['capacity_bytes']
    assert scheduled_sync(a,b,NetworkConfig(100,1),'FIFO')['pending']==0
    assert scheduled_sync(a,b,NetworkConfig(100,1),'FIFO')['bytes_sent']==0

def test_skip_large():
    p=[op(1,'urgent '*1000),op(2,'routine')]; a,b=Device('A',p),Device('B',[])
    result=scheduled_sync(a,b,NetworkConfig(4,1),'Urgency-only',urgency=urgency)
    assert b.ops==[p[1]] and result['pending']==1
