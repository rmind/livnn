import pytest


def approx(values: list):
    result = []
    for v in values:
        if isinstance(v, list):
            result.extend(approx(v))
        else:
            result.append(pytest.approx(v, rel=1e-6, abs=1e-6))
    return result
