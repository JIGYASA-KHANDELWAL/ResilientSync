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

    def _write(self, category, description, location, record_id=None):
        if category not in CATEGORIES:
            raise ValueError('Invalid category')
        description, location = description.strip(), location.strip()
        if not description or not location:
            raise ValueError('Description and location are required')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            action = 'create' if record_id is None else 'update'
            version = 1
            if record_id is None:
                record_id = str(uuid4())
            else:
                previous = db.execute('SELECT version FROM records WHERE record_id=?', (record_id,)).fetchone()
                if previous is None:
                    raise KeyError(record_id)
                version = previous['version'] + 1
            now = datetime.now(timezone.utc).isoformat()
            record = dict(record_id=record_id, category=category, description=description,
                          location=location, updated_at=now, version=version)
            db.execute('''INSERT INTO records VALUES (:record_id,:category,:description,:location,:updated_at,:version)
                ON CONFLICT(record_id) DO UPDATE SET category=excluded.category,
                description=excluded.description, location=excluded.location,
                updated_at=excluded.updated_at, version=excluded.version''', record)
            db.execute('''INSERT INTO operations(operation_id,record_id,origin,action,payload,created_at)
                VALUES (?,?,?,?,?,?)''', (str(uuid4()), record_id, self.device, action,
                json.dumps(record, sort_keys=True, ensure_ascii=False), now))
        return record_id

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
