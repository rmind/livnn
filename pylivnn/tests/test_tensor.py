#
# This file is in the public domain.
#

from array import array

import pytest

from livnn.tensor import Tensor


def test_tensor_from_bytes():
    buf = array("f", [1, 2, 3, 4]).tobytes()
    t = Tensor.from_bytes((1, 1, 1, 4), buf)
    assert t.to_list() == [[[[1.0, 2.0, 3.0, 4.0]]]]
    assert str(t) == "[[[[1.0, 2.0, 3.0, 4.0]]]]"


def test_tensor_from_list():
    v = [
        [
            [
                [1, 5],
                [5, 3],
            ],
            [
                [3, 5],
                [3, 5],
            ],
            [
                [5, 1],
                [5, 1],
            ],
        ],
        [
            [
                [2, 3],
                [3, 5],
            ],
            [
                [5, 3],
                [3, 2],
            ],
            [
                [1, 1],
                [1, 1],
            ],
        ],
        [
            [
                [1, 2],
                [3, 4],
            ],
            [
                [5, 6],
                [7, 8],
            ],
            [
                [1, 1],
                [1, 1],
            ],
        ],
    ]
    t = Tensor.from_list(v)
    assert t.get_shape() == (3, 3, 2, 2)
    assert t.to_list() == v


def test_tensor_larger():
    v = [x for x in range(4096 * 2 + 2)]  # cross the page boundary
    buf = array("f", v).tobytes()
    t = Tensor.from_bytes((2, 1, 1, 4097), buf)
    batch0, batch1 = t.to_list()
    assert (batch0[0][0] + batch1[0][0]) == v


def test_tensor_memview():
    t = Tensor.from_list([[[[1]]]])
    m = t.to_memoryview()
    assert m[0] == 1

    with pytest.raises(TypeError) as e:
        m[0] = 1
    assert "cannot modify read-only memory" in str(e)


def test_tensor_invalid_shape():
    v = [
        [
            [
                [1],
            ],
            [
                [2],
            ],
            [
                [3],
            ],
        ],
        [
            [
                [4],
            ],
            [
                [5],
            ],
            [
                [6, 7],
            ],
        ],
    ]
    with pytest.raises(ValueError) as e:
        Tensor.from_list(v)
    assert "invalid tensor" in str(e)


def test_tensor_unsupported_shape():
    with pytest.raises(ValueError) as e:
        Tensor.from_list([1])
    assert "tensor shape must be 4-dimensional" in str(e)
