from database import initialize_databases, DeviceDB
from network_simulator import NetworkConfig, simulate_sync, operation_size, capacity_bytes
import pytest

@pytest.fixture
def devices(tmp_path):
    a,b,c = initialize_databases(tmp_path).values()
    for i in range(3): a.create_record('Medical', f'Help {i} é', 'Camp')
    return a,b,c

def test_capacity():
    assert capacity_bytes(8,3)==3000
    with pytest.raises(ValueError): capacity_bytes(-1,3)

def test_offline(devices):
    a,b,c=devices
    r=simulate_sync(a,b,NetworkConfig(online_devices=('A',)))
    assert r['status']=='offline' and not b.list_records()

def test_zero_budget(devices):
    a,b,c=devices
    r=simulate_sync(a,b,NetworkConfig(0,3))
    assert r['bytes_sent']==0 and r['pending']==3

def test_exact_budget(devices):
    a,b,c=devices
    size=operation_size(a.export_operations()[0])
    r=simulate_sync(a,b,NetworkConfig(8,size/1000))
    assert r['bytes_sent']==size and r['forward']==1 and r['pending']==2

def test_resume(devices,tmp_path):
    a,b,c=devices
    r=simulate_sync(a,b,NetworkConfig(100,10,interrupt_after=1))
    assert r['status']=='interrupted' and r['forward']==1
    b=DeviceDB('B',tmp_path)
    r=simulate_sync(a,b,NetworkConfig(100,10))
    assert r['forward']==2 and r['pending']==0
    assert a.list_records()==b.list_records()
    assert simulate_sync(a,b)['bytes_sent']==0

def test_shared_budget(devices):
    a,b,c=devices
    b.create_record('Rescue','Help','Camp')
    r=simulate_sync(a,b,NetworkConfig(8,1))
    assert r['bytes_sent']<=1000
    r=simulate_sync(a,b,NetworkConfig(100,10))
    assert r['pending']==0 and a.list_records()==b.list_records()

def test_multihop(devices):
    a,b,c=devices
    simulate_sync(a,b,NetworkConfig(100,10))
    simulate_sync(b,c,NetworkConfig(100,10))
    assert a.list_records()==c.list_records()

def test_scheduler(devices):
    a,b,c=devices
    r=simulate_sync(a,b,NetworkConfig(100,10,interrupt_after=1),scheduler=lambda ops: reversed(ops))
    assert r['forward']==1 and b.list_records()[0]['description']=='Help 2 é'
