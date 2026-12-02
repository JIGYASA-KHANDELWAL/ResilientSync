from database import initialize_databases, DeviceDB
from sync_engine import synchronize, transfer
import json
import pytest

def test_exchange(tmp_path):
    a,b,c=initialize_databases(tmp_path).values()
    a.create_record('Medical','Help','Camp'); b.create_record('Rescue','Help','Bridge')
    assert synchronize(a,b)=={'forward':1,'reverse':1}
    assert a.list_records()==b.list_records()
    assert synchronize(a,b)=={'forward':0,'reverse':0}
    assert transfer(b,c)==2
    assert c.list_records()==a.list_records()

def test_conflict_resolution(tmp_path):
    a,b,c=initialize_databases(tmp_path).values()
    rid=a.create_record('Medical','Help','Camp'); synchronize(a,b)
    a.update_record(rid,'Medical','Delivered','Camp'); b.update_record(rid,'Medical','Exhausted','Camp')
    synchronize(a,b)
    assert len(a.heads(rid))==len(b.heads(rid))==2
    assert a.list_records()==b.list_records()
    a.update_record(rid,'Medical','Verified','Camp'); synchronize(a,b)
    assert len(b.heads(rid))==1
    assert b.list_records()[0]['description']=='Verified'

def test_reverse_order(tmp_path):
    a,b,c=initialize_databases(tmp_path).values()
    rid=a.create_record('Medical','Help','Camp'); a.update_record(rid,'Medical','Done','Camp')
    for op in reversed(a.export_operations()): assert b.receive(op)
    assert a.list_records()==b.list_records()
    assert not b.receive(a.export_operations()[0])

def test_restart(tmp_path):
    a,b,c=initialize_databases(tmp_path).values()
    rid=a.create_record('Medical','Help','Camp'); transfer(a,b)
    b=DeviceDB('B',tmp_path)
    assert json.loads(b.heads(rid)[0]['clock'])=={'A':1}
    assert transfer(a,b)==0

def test_collision(tmp_path):
    a,b,c=initialize_databases(tmp_path).values()
    a.create_record('Medical','Help','Camp'); transfer(a,b)
    op=a.export_operations()[0]; op['created_at']='changed'
    with pytest.raises(ValueError): b.receive(op)

def test_migration(tmp_path):
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('legacy',Path(__file__).with_name('legacy_fixture.py'))
    legacy=importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
    old=legacy.DeviceDB('A',tmp_path)
    rid=old.create_record('Medical','Help','Camp'); old.update_record(rid,'Medical','Done','Camp')
    records=old.list_records(); ops=old.list_operations()
    new=DeviceDB('A',tmp_path)
    assert new.list_records()==records and new.list_operations()==ops
    assert json.loads(new.heads(rid)[0]['clock'])=={'A':2}
    assert DeviceDB('A',tmp_path).export_operations()==new.export_operations()
