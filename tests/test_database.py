import json
import sqlite3
import pytest
from database import DeviceDB, initialize_databases

@pytest.fixture
def devices(tmp_path):
    return initialize_databases(tmp_path)

def test_independent_devices(devices):
    devices['A'].create_record('Medical', 'Help needed', 'School')
    assert len(devices['A'].list_records()) == 1
    assert devices['B'].list_records() == devices['C'].list_records() == []

def test_persistence(devices, tmp_path):
    rid = devices['A'].create_record('Rescue', 'People trapped', 'Bridge')
    reopened = DeviceDB('A', tmp_path)
    assert reopened.list_records()[0]['record_id'] == rid
    assert len(reopened.list_operations()) == 1

def test_update_history(devices):
    db = devices['A']
    rid = db.create_record('Supplies', 'Water needed', 'Camp')
    db.update_record(rid, 'Supplies', 'Water delivered', 'Camp')
    assert len(db.list_records()) == 1
    assert db.list_records()[0]['version'] == 2
    ops = db.list_operations()
    assert [o['action'] for o in ops] == ['create', 'update']
    assert json.loads(ops[0]['payload'])['description'] == 'Water needed'
    assert json.loads(ops[1]['payload'])['description'] == 'Water delivered'

def test_unique_ids(devices):
    ids = [db.create_record('Medical', 'Help', 'Camp') for db in devices.values()]
    assert len(set(ids)) == 3
    assert len({db.list_operations()[0]['operation_id'] for db in devices.values()}) == 3

def test_validation(devices):
    db = devices['A']
    with pytest.raises(ValueError):
        db.create_record('Medical', '  ', 'Camp')
    with pytest.raises(KeyError):
        db.update_record('missing', 'Medical', 'Help', 'Camp')
    assert db.list_records() == db.list_operations() == []

def test_duplicate_operation_rejected(devices):
    db = devices['A']
    db.create_record('Medical', 'Help', 'Camp')
    with pytest.raises(sqlite3.IntegrityError):
        with db.connection() as conn:
            conn.execute('''INSERT INTO operations(operation_id,record_id,origin,action,payload,created_at)
                SELECT operation_id,record_id,origin,action,payload,created_at FROM operations''')
    assert len(db.list_operations()) == 1

def test_immutable_history(devices):
    db = devices['A']
    db.create_record('Medical', 'Help', 'Camp')
    for sql in ('DELETE FROM operations', "UPDATE operations SET origin='B'"):
        with pytest.raises(sqlite3.IntegrityError):
            with db.connection() as conn:
                conn.execute(sql)
    assert len(db.list_operations()) == 1

def test_atomic_rollback(devices):
    db = devices['A']
    with db.connection() as conn:
        conn.execute("CREATE TRIGGER fail_insert BEFORE INSERT ON operations BEGIN SELECT RAISE(ABORT, 'test failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        db.create_record('Medical', 'Help', 'Camp')
    assert db.list_records() == db.list_operations() == []
