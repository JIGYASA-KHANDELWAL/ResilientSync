from database import initialize_databases
from dashboard_utils import seed_demo,snapshot,pair_status,utilization,topology
from network_simulator import simulate_sync,NetworkConfig

def test_seed(tmp_path):
    d=initialize_databases(tmp_path); assert seed_demo(d)==12; assert seed_demo(d)==0

def test_isolation(tmp_path):
    a=initialize_databases(tmp_path/'main'); b=initialize_databases(tmp_path/'demo'); seed_demo(b); assert all(not x.list_records() for x in a.values())

def test_snapshot(tmp_path):
    d=initialize_databases(tmp_path); seed_demo(d); r=snapshot(d,['A']); assert [x['records'] for x in r]==[6,3,3]; assert sum(x['connected'] for x in r)==1

def test_pairs(tmp_path):
    d=initialize_databases(tmp_path); seed_demo(d); p=pair_status(d,['A','B']); assert p[0]['pending']==9 and p[0]['connected']; assert not p[1]['connected']

def test_convergence(tmp_path):
    d=initialize_databases(tmp_path); seed_demo(d); simulate_sync(d['A'],d['B'],NetworkConfig(100,10)); assert pair_status(d,['A','B'])[0]['pending']==0

def test_utilization():
    assert utilization(dict(capacity_bytes=100,bytes_sent=25))==25; assert utilization(dict(capacity_bytes=0,bytes_sent=0))==0

def test_topology(tmp_path):
    d=initialize_databases(tmp_path); f=topology(snapshot(d,['A']),pair_status(d,['A'])); assert len(f.data)==6 and len(f.layout.annotations)==3
