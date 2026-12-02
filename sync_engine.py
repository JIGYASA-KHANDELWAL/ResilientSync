def transfer(source, target):
    known = {o['operation_id'] for o in target.export_operations()}
    return sum(target.receive(o) for o in source.export_operations() if o['operation_id'] not in known)


def synchronize(first, second):
    return {'forward': transfer(first, second), 'reverse': transfer(second, first)}
