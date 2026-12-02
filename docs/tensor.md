# Tensor

A `Tensor` is a multi-dimensional array, used to pass data in and out of
layers (see the [layers page](layers.md)).  In LivNN, a tensor is currently
always 4-dimensional, representing:
```
[B = batch_size, C = channels, H = height, W = width]
```
Values are stored as 32-bit floats, with channels and batch items stacked
up together in memory.

## Interface

`Tensor` instances are created through one of the factory classmethods below,
each of which determines the tensor's shape and copies in the given values.

```python
Tensor.from_list(values: list)
```
- `values` – a nested list (4 levels deep: batch, channel, height, width)
  with the tensor's values; the shape is inferred from the nesting.  All
  sibling sub-lists at each level must have the same shape, and the
  inferred shape must be 4-dimensional, otherwise `ValueError` is raised.

```python
Tensor.from_bytes(shape: tuple[int, int, int, int], buf: bytes | bytearray | memoryview)
```
- `shape` – an explicit `(batch_size, channels, height, width)` tuple.
- `buf` – a flat buffer of 32-bit floats; its length must equal
  `batch_size * channels * height * width * 4` bytes.

```python
Tensor.from_numpy(values: numpy.ndarray)
```
- `values` – a 4-dimensional NumPy array; it is converted to a contiguous
  `float32` array internally.  Requires `numpy` to be installed.

### Methods

- `get_shape()` – return the tensor's shape as
  `(batch_size, channels, height, width)` tuple.
- `assign(values: list | tuple | bytes | memoryview)` – overwrite the
  tensor's values in place, without changing its shape; `values` must
  contain the same number of elements as the tensor.
- `to_list(flatten: bool = False)` – return the values as nested
  lists matching the tensor's shape, or as a single flat list if
  `flatten=True`.
- `to_memoryview()` – a read-only, flat `float` memoryview over the
  tensor's values (avoids copying into Python lists).
- `to_numpy()` – copy the tensor into a 4-dimensional NumPy `float32` array.
  Requires `numpy` to be installed.

## Examples

Basic usage:

```python
from livnn.tensor import Tensor

t = Tensor.from_list(
    [
        [
            [
                [1, 5],
                [5, 3],
            ],
        ],
    ]
)
print(t.get_shape())           # (1, 1, 2, 2)
print(t.to_list())             # [[[[1.0, 5.0], [5.0, 3.0]]]]
print(t.to_list(flatten=True)) # [1.0, 5.0, 5.0, 3.0]

m = t.to_memoryview()
print(m[0])  # 1.0

t.assign([[[9, 9], [9, 9]]])
print(t)  # [[[[9.0, 9.0], [9.0, 9.0]]]]
```

From NumPy:

```python
import numpy as np

from livnn.tensor import Tensor

arr = np.array([[[[1, 2], [3, 4]]]], dtype=np.float32)
t = Tensor.from_numpy(arr)
print(t.to_numpy())
```
