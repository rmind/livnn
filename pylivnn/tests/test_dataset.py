#
# This file is in the public domain.
#

import pytest

from livnn.dataset import Dataset, DatasetItem


def test_basic_dataset_item():
    item = DatasetItem([1, 2, 3, 4], 1)
    assert item.values == [1, 2, 3, 4]
    assert item.targets == 1

    item = DatasetItem(list(range(4096 * 2 + 1)), [0, 1, 0, 0, 1])
    assert item.values == list(range(4096 * 2 + 1))
    assert item.targets == [0, 1, 0, 0, 1]


def test_basic_dataset_item_errors():
    with pytest.raises(TypeError) as e:
        DatasetItem({1: 1}, 0)
    assert "expected list, tuple, bytes or memoryview" in str(e)
    with pytest.raises(ValueError) as e:
        DatasetItem([], 0)
    assert "no values given" in str(e)


def test_basic_dataset():
    ds = Dataset((1, 1, 2, 2), 2)
    ds.add(DatasetItem([1, 2, 3, 4], [0, 1]))
    ds.add(DatasetItem([6, 7, 8, 9], [1, 0]))
    assert len(ds) == 2
