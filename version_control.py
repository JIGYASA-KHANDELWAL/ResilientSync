import json
from enum import Enum


DEVICES = ("A", "B", "C")


class ClockRelation(str, Enum):
    BEFORE = "BEFORE"
    AFTER = "AFTER"
    EQUAL = "EQUAL"
    CONCURRENT = "CONCURRENT"


def validate_clock(clock):
    """Validate and normalize a vector clock."""
    if not isinstance(clock, dict):
        raise ValueError("Clock must be a dictionary")

    normalized = {}

    for device, counter in clock.items():
        if not isinstance(device, str) or not device.strip():
            raise ValueError("Invalid device identifier")

        if type(counter) is not int or counter < 0:
            raise ValueError(
                "Clock counters must be non-negative integers"
            )

        normalized[device] = counter

    return normalized


def create_clock(devices=DEVICES):
    """Create a vector clock initialized to zero."""
    return validate_clock({
        device: 0 for device in devices
    })


def increment_clock(clock, device):
    """Increment a device counter without modifying the input."""
    result = validate_clock(clock)

    if not isinstance(device, str) or not device.strip():
        raise ValueError("Invalid device identifier")

    result[device] = result.get(device, 0) + 1

    return result


def merge_clocks(first, second):
    """Merge clocks using component-wise maximum."""
    first = validate_clock(first)
    second = validate_clock(second)

    devices = sorted(set(first) | set(second))

    return {
        device: max(
            first.get(device, 0),
            second.get(device, 0)
        )
        for device in devices
    }


def compare_clocks(first, second):
    """Determine the causal relationship between two clocks."""
    first = validate_clock(first)
    second = validate_clock(second)

    devices = set(first) | set(second)

    smaller = any(
        first.get(device, 0) < second.get(device, 0)
        for device in devices
    )

    greater = any(
        first.get(device, 0) > second.get(device, 0)
        for device in devices
    )

    if smaller and greater:
        return ClockRelation.CONCURRENT

    if smaller:
        return ClockRelation.BEFORE

    if greater:
        return ClockRelation.AFTER

    return ClockRelation.EQUAL


def serialize_clock(clock):
    """Serialize a clock for persistent storage."""
    return json.dumps(
        validate_clock(clock),
        sort_keys=True,
        separators=(",", ":")
    )


def deserialize_clock(value):
    """Restore a serialized vector clock."""
    return validate_clock(json.loads(value))


if __name__ == "__main__":
    original = increment_clock(create_clock(), "A")

    clock_a = increment_clock(original, "A")
    clock_b = increment_clock(original, "B")

    print("Original:", original)
    print("Device A:", clock_a)
    print("Device B:", clock_b)

    print(
        "Relationship:",
        compare_clocks(clock_a, clock_b).value
    )

    print("Merged clock:", merge_clocks(clock_a, clock_b))
    print("VECTOR CLOCK DEMONSTRATION COMPLETED")
