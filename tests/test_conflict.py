import pytest
from conflict_detector import find_conflicts

def record(i,location='Camp 1',category='Medical'):
    return dict(record_id=i,location=location,category=category,description=str(i))

def test_flag():
    assert len(find_conflicts([record(1),record(2)],scorer=lambda p:[.9,.9]))==1

def test_low():
    assert not find_conflicts([record(1),record(2)],scorer=lambda p:[.2,.3])

def test_reverse():
    assert find_conflicts([record(1),record(2)],scorer=lambda p:[.2,.9])[0]['contradiction']==.9

@pytest.mark.parametrize('rows', [[],[record(1)],[record(1),record(1)],[record(1),record(2,'Camp 2')],[record(1),record(2,category='Rescue')]])
def test_excluded(rows):
    assert not find_conflicts(rows,scorer=lambda p:pytest.fail('unexpected inference'))

def test_threshold():
    with pytest.raises(ValueError): find_conflicts([],1.1)

def test_invalid_scores():
    with pytest.raises(ValueError): find_conflicts([record(1),record(2)],scorer=lambda p:[float('nan'),.9])
