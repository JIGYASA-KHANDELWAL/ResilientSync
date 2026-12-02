import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

DEVICES = ('A', 'B', 'C')
CATEGORIES = ('Medical', 'Rescue', 'Shelter', 'Supplies', 'Administration')
DATA_DIR = Path(__file__).resolve().parent / 'data'

class DeviceDB:
    def __init__(self, device, data_dir=DATA_DIR):
        if device not in DEVICES:
            raise ValueError('Invalid device')
        self.device = device
        self.path = Path(data_dir) / f'device_{device.lower()}.db'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    location TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    version INTEGER NOT NULL CHECK(version >= 1)
                );
                CREATE TABLE IF NOT EXISTS operations (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation_id TEXT NOT NULL UNIQUE,
                    record_id TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    action TEXT NOT NULL CHECK(action IN ('create','update')),
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS operations_no_update
                BEFORE UPDATE ON operations BEGIN
                    SELECT RAISE(ABORT, 'Operation log is immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS operations_no_delete
                BEFORE DELETE ON operations BEGIN
                    SELECT RAISE(ABORT, 'Operation log is immutable');
                END;
            ''')

        self.migrate()

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA synchronous=FULL')
            with db:
                yield db
        finally:
            db.close()

    def migrate(self):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS clocks (operation_id TEXT PRIMARY KEY REFERENCES operations(operation_id), clock TEXT NOT NULL)')
            for row in db.execute('SELECT * FROM operations WHERE operation_id NOT IN (SELECT operation_id FROM clocks) ORDER BY sequence').fetchall():
                payload = json.loads(row['payload'])
                if row['origin'] != self.device:
                    raise ValueError('Unexpected legacy remote operation')
                clock = {row['origin']: payload['version']}
                db.execute('INSERT INTO clocks VALUES (?,?)', (row['operation_id'], json.dumps(clock, sort_keys=True)))

    def _heads(self, db, rid):
        from version_control import compare_clocks, ClockRelation
        rows = [dict(r) for r in db.execute('SELECT o.*, c.clock FROM operations o JOIN clocks c USING(operation_id) WHERE record_id=?', (rid,))]
        return sorted([r for r in rows if not any(compare_clocks(json.loads(r['clock']), json.loads(t['clock'])) == ClockRelation.BEFORE for t in rows)], key=lambda r:r['operation_id'])

    def heads(self, rid):
        with self.connection() as db:
            return self._heads(db, rid)

    def _project(self, db, rid):
        heads = self._heads(db, rid)
        record = json.loads(heads[-1]['payload'])
        db.execute('INSERT INTO records VALUES (:record_id,:category,:description,:location,:updated_at,:version) ON CONFLICT(record_id) DO UPDATE SET category=excluded.category, description=excluded.description, location=excluded.location, updated_at=excluded.updated_at, version=excluded.version', record)

    def _write(self, category, description, location, record_id=None):
        from version_control import merge_clocks, increment_clock
        if category not in CATEGORIES:
            raise ValueError('Invalid category')
        description, location = description.strip(), location.strip()
        if not description or not location:
            raise ValueError('Description and location are required')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            action = 'create' if record_id is None else 'update'
            clock = {}
            version = 1
            if record_id is None:
                record_id = str(uuid4())
            else:
                heads = self._heads(db, record_id)
                if not heads:
                    raise KeyError(record_id)
                for head in heads:
                    clock = merge_clocks(clock, json.loads(head['clock']))
                version = max(json.loads(h['payload'])['version'] for h in heads) + 1
            clock = increment_clock(clock, self.device)
            now = datetime.now(timezone.utc).isoformat()
            record = dict(record_id=record_id, category=category, description=description, location=location, updated_at=now, version=version)
            oid = str(uuid4())
            db.execute('INSERT INTO operations(operation_id,record_id,origin,action,payload,created_at) VALUES (?,?,?,?,?,?)', (oid,record_id,self.device,action,json.dumps(record,sort_keys=True,ensure_ascii=False),now))
            db.execute('INSERT INTO clocks VALUES (?,?)', (oid,json.dumps(clock,sort_keys=True)))
            self._project(db, record_id)
        return record_id

    def export_operations(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute('SELECT o.operation_id,o.record_id,o.origin,o.action,o.payload,o.created_at,c.clock FROM operations o JOIN clocks c USING(operation_id) ORDER BY sequence')]

    def receive(self, op):
        from version_control import validate_clock
        keys = ('operation_id','record_id','origin','action','payload','created_at','clock')
        op = {k:op[k] for k in keys}
        clock = validate_clock(json.loads(op['clock']))
        payload = json.loads(op['payload'])
        if op['origin'] not in DEVICES or clock.get(op['origin'],0)<1 or payload['record_id'] != op['record_id'] or payload['category'] not in CATEGORIES or not payload['description'].strip() or not payload['location'].strip() or type(payload['version']) is not int or payload['version']<1:
            raise ValueError('Invalid operation')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT o.operation_id,o.record_id,o.origin,o.action,o.payload,o.created_at,c.clock FROM operations o JOIN clocks c USING(operation_id) WHERE operation_id=?',(op['operation_id'],)).fetchone()
            if old:
                if dict(old) != op:
                    raise ValueError('Operation ID collision')
                return False
            db.execute('INSERT INTO operations(operation_id,record_id,origin,action,payload,created_at) VALUES (?,?,?,?,?,?)', tuple(op[k] for k in keys[:-1]))
            db.execute('INSERT INTO clocks VALUES (?,?)',(op['operation_id'],op['clock']))
            self._project(db,op['record_id'])
            return True

    def create_record(self, category, description, location):
        return self._write(category, description, location)

    def update_record(self, record_id, category, description, location):
        return self._write(category, description, location, record_id)

    def list_records(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute('SELECT * FROM records ORDER BY updated_at, record_id')]

    def list_operations(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute('SELECT * FROM operations ORDER BY sequence')]


def initialize_databases(data_dir=DATA_DIR):
    return {device: DeviceDB(device, data_dir) for device in DEVICES}

if __name__ == '__main__':
    for device, db in initialize_databases().items():
        print(f'Device {device}: {db.path} | {len(db.list_records())} records')
