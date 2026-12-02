from database import initialize_databases, DeviceDB
from dashboard_utils import seed_demo, pair_status
from arcs import scheduled_sync
from network_simulator import NetworkConfig
import numpy as np


def logs(db):
    return {o['operation_id']: o for o in db.export_operations()}


def test_interrupted_ai_multihop(tmp_path):
    devices = initialize_databases(tmp_path)
    a,b,c = devices.values()
    assert seed_demo(devices)==12
    original = {k:v for db in devices.values() for k,v in logs(db).items()}
    models = dict(urgency=lambda texts:[{'urgency_score':.8} for _ in texts], encoder=lambda texts:np.ones((len(texts),384)), nli=lambda pairs:[.2]*len(pairs))
    result=scheduled_sync(a,b,NetworkConfig(64,8,('A','B'),2),'ARCS',**models)
    assert result['forward']+result['reverse']==2
    assert result['pending']>0
    assert result['ranking']
    scheduled_sync(a,b,NetworkConfig(64,8,('A','B')),'ARCS',**models)
    scheduled_sync(b,c,NetworkConfig(64,8,('B','C')),'ARCS',**models)
    assert logs(c)==original
    scheduled_sync(c,a,NetworkConfig(64,8),'FIFO')
    assert all(logs(db)==original for db in devices.values())
    assert all(p['pending']==0 for p in pair_status(devices,('A','B','C')))
    assert logs(DeviceDB('B',tmp_path))==original
    assert scheduled_sync(a,b,NetworkConfig(64,8),'FIFO')['bytes_sent']==0


def test_concurrent_edit_survives_multihop(tmp_path):
    a,b,c=initialize_databases(tmp_path).values()
    cfg=NetworkConfig(64,8)
    rid=a.create_record('Rescue','Bridge status unknown','Bridge')
    scheduled_sync(a,b,cfg)
    a.update_record(rid,'Rescue','Bridge open','Bridge')
    b.update_record(rid,'Rescue','Bridge closed','Bridge')
    scheduled_sync(a,c,cfg); scheduled_sync(b,c,cfg); scheduled_sync(c,a,cfg)
    assert len(a.heads(rid))==len(b.heads(rid))==len(c.heads(rid))==2
    c.update_record(rid,'Rescue','Verified bridge closed','Bridge')
    scheduled_sync(c,a,cfg); scheduled_sync(c,b,cfg)
    assert all(len(db.heads(rid))==1 for db in (a,b,c))
    assert logs(a)==logs(b)==logs(c)
    assert len(logs(a))==4
