import pytest

from version_control import (
    ClockRelation,
    create_clock,
    increment_clock,
    merge_clocks,
    compare_clocks,
    serialize_clock,
    deserialize_clock,
)


def test_create_clock():
    assert create_clock() == {
        "A": 0, "B": 0, "C": 0
    }


def test_increment_clock():
    clock = create_clock()
    updated = increment_clock(clock, "A")

    assert updated == {"A": 1, "B": 0, "C": 0}


def test_increment_does_not_mutate_original():
    original = create_clock()
    increment_clock(original, "A")

    assert original["A"] == 0


def test_before():
    first = {"A": 1, "B": 0}
    second = {"A": 2, "B": 1}

    assert compare_clocks(
        first, second
    ) == ClockRelation.BEFORE


def test_after():
    first = {"A": 3, "B": 2}
    second = {"A": 1, "B": 2}

    assert compare_clocks(
        first, second
    ) == ClockRelation.AFTER


def test_equal():
    first = {"A": 2, "B": 1}
    second = {"A": 2, "B": 1}

    assert compare_clocks(
        first, second
    ) == ClockRelation.EQUAL


def test_concurrent():
    first = {"A": 2, "B": 0}
    second = {"A": 1, "B": 1}

    assert compare_clocks(
        first, second
    ) == ClockRelation.CONCURRENT


def test_merge():
    first = {"A": 3, "B": 1, "C": 0}
    second = {"A": 1, "B": 4, "C": 2}

    assert merge_clocks(first, second) == {
        "A": 3, "B": 4, "C": 2
    }


def test_merge_commutative():
    first = {"A": 2, "B": 1}
    second = {"A": 1, "B": 3}

    assert merge_clocks(
        first, second
    ) == merge_clocks(second, first)


def test_merge_idempotent():
    clock = {"A": 2, "B": 3}

    assert merge_clocks(clock, clock) == clock


def test_merge_associative():
    a = {"A": 1, "B": 2}
    b = {"A": 3, "B": 1}
    c = {"A": 2, "C": 4}

    assert merge_clocks(
        merge_clocks(a, b), c
    ) == merge_clocks(a, merge_clocks(b, c))


def test_serialization_round_trip():
    clock = {"A": 4, "B": 2, "C": 1}

    assert deserialize_clock(
        serialize_clock(clock)
    ) == clock


def test_missing_device_treated_as_zero():
    first = {"A": 1}
    second = {"A": 1, "B": 0}

    assert compare_clocks(
        first, second
    ) == ClockRelation.EQUAL


def test_negative_counter_rejected():
    with pytest.raises(ValueError):
        increment_clock({"A": -1}, "A")


def test_invalid_counter_rejected():
    with pytest.raises(ValueError):
        increment_clock({"A": "1"}, "A")


def test_new_device_supported():
    clock = increment_clock({"A": 1}, "D")

    assert clock == {"A": 1, "D": 1}
