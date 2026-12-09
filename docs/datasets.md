# Datasets

A `Dataset` holds the training items (inputs and their targets) and groups
them into mini-batches used by [training](nn.md#training-backpropagation).

```python
Dataset(shape: tuple[int, int, int, int], target_count: int)
```
- `shape` – the `(batch_size, channels, height, width)` tuple; must match
  the `batch_size` of the `NN` it will be used to train and the dimensions
  of its input layer.
- `target_count` – the number of target values associated with each item
  (e.g. the number of classes).

Items are added using the `add()` method, which accepts either a single
`DatasetItem` or a list of them:

```python
DatasetItem(values: list | tuple | bytes | memoryview, targets: int | list)
```
- `values` – the flattened input values for one item; its length must
  equal `channels * height * width`.
- `targets` – either a single class index (an `int`, for classification
  with `target_count` classes), or a vector (`list`/`tuple`) of
  `target_count` values (e.g. a one-hot vector, multi-label targets, or
  regression targets).

## Example

```python
from livnn.dataset import Dataset, DatasetItem

CASES = (
    # Values; XOR result.
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
)

# One item per mini-batch; we use "width" to represent the 2 values, while
# the rest of the 4D shape is just 1s. One target value (the XOR result)
# per item.

ds = Dataset((1, 1, 1, 2), 1)
ds.add([DatasetItem(inp, [out]) for inp, out in CASES])

print(len(ds))  # 4
```
