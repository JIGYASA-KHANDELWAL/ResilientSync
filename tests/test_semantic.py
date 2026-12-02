import numpy as np
import pytest
from semantic_engine import find_duplicates, embeddings

class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[1,0] if t != 'unrelated' else [0,1] for t in texts])

def record(i, text='similar', location='Camp', category='Medical'):
    return dict(record_id=i, description=text, location=location, category=category)

def test_match():
    assert len(find_duplicates([record('a'),record('b')],model=FakeModel())) == 1

def test_unrelated():
    assert not find_duplicates([record('a'),record('b','unrelated')],model=FakeModel())

def test_same_id():
    assert not find_duplicates([record('a'),record('a')],model=FakeModel())

def test_location():
    assert not find_duplicates([record('a'),record('b',location='Other')],model=FakeModel())

def test_category():
    assert not find_duplicates([record('a'),record('b',category='Supplies')],model=FakeModel())

def test_normalized_context():
    assert find_duplicates([record('a'),record('b',location=' CAMP ')],model=FakeModel())

def test_empty():
    assert find_duplicates([]) == []

def test_threshold():
    with pytest.raises(ValueError): find_duplicates([],1.1)

def test_embeddings():
    assert np.allclose(np.linalg.norm(embeddings(['similar'],FakeModel()),axis=1),1)
