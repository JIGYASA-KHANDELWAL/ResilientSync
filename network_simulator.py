import json
import math
from dataclasses import dataclass


def operation_size(op):
    return len(json.dumps(op, ensure_ascii=False, sort_keys=True,
                          separators=(',', ':')).encode('utf-8'))


def capacity_bytes(bandwidth_kbps, duration_seconds):
    for value in (bandwidth_kbps, duration_seconds):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Bandwidth and duration must be finite and nonnegative')
    return math.floor(bandwidth_kbps * 1000 * duration_seconds / 8)


@dataclass(frozen=True)
class NetworkConfig:
    bandwidth_kbps: float = 8
    duration_seconds: float = 3
    online_devices: tuple = ('A', 'B', 'C')
    interrupt_after: int | None = None


def missing_operations(source, target):
    known = {op['operation_id']: op for op in target.export_operations()}
    pending = []
    for op in source.export_operations():
        oid = op['operation_id']
        if oid in known:
            if known[oid] != op:
                raise ValueError('Operation ID collision')
        else:
            pending.append(op)
    return pending


def simulate_sync(first, second, config=NetworkConfig(), scheduler=None, *, receiver_scheduler=None, skip_oversize=False):
    """One bidirectional contact, with a shared payload-byte budget.

    scheduler optionally returns a reordered list of pending operations.
    Complete operations are committed individually; no partial writes.
    """
    if first.device == second.device:
        raise ValueError('Select different devices')
    budget = capacity_bytes(config.bandwidth_kbps, config.duration_seconds)
    limit = config.interrupt_after
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError('Interruption limit must be a nonnegative integer')
    result = dict(capacity_bytes=budget, bytes_sent=0, forward=0, reverse=0,
                  status='complete', pending=0)
    online = all(d.device in config.online_devices for d in (first, second))
    if not online:
        result.update(status='offline', pending=None)
        return result
    for source, target, direction in ((first, second, 'forward'), (second, first, 'reverse')):
        pending = missing_operations(source, target)
        if scheduler is not None or receiver_scheduler is not None:
            ordered = list(receiver_scheduler(pending.copy(), target, budget-result['bytes_sent']) if receiver_scheduler is not None else scheduler(pending.copy()))
            if sorted(ordered, key=lambda o:o['operation_id']) != sorted(pending, key=lambda o:o['operation_id']):
                raise ValueError('Scheduler must return a permutation of pending operations')
            pending = ordered
        for op in pending:
            if limit is not None and result['forward'] + result['reverse'] >= limit:
                result['status'] = 'interrupted'
                break
            size = operation_size(op)
            if size > budget - result['bytes_sent']:
                result['status'] = 'capacity_limited'
                if skip_oversize:
                    continue
                break
            result['bytes_sent'] += size
            if target.receive(op):
                result[direction] += 1
        if result['status'] == 'interrupted' or (result['status'] == 'capacity_limited' and not skip_oversize):
            break
    result['pending'] = len(missing_operations(first, second)) + len(missing_operations(second, first))
    if result['pending'] == 0:
        result['status'] = 'complete'
    return result
