#
# Use is subject to license terms, as specified in the LICENSE file.
#

from array import array

from livnn.tensor_base import TensorBase

try:
    import numpy as np
except ImportError:
    np = None

try:
    import polars as pl
except ImportError:
    pl = None

try:
    import pandas as pd
except ImportError:
    pandas = None


class Tensor(TensorBase):
    """
    Tensor object abstracts dimensions and volume passed to the layers.
    In this library, tensor is a 4-dimensional structure defined by:

        [B = batch_size, C = channels, H = height, W = width]
    """

    def __str__(self):
        return str(self.to_list())

    @classmethod
    def _get_shape(cls, values):
        """
        Return the shape of an arbitrarily multi-dimensional array.
        """

        if not isinstance(values, (list, tuple)):
            return ()
        if len(values) == 0:
            return (0,)

        sub_shapes = [cls._get_shape(item) for item in values]
        shape_0 = sub_shapes[0]

        i = next((i for i, s in enumerate(sub_shapes) if s != shape_0), None)
        if i is not None:
            raise ValueError(
                f"invalid tensor: element 0 has shape {shape_0} but "
                f"element {i} has shape {sub_shapes[i]}"
            )
        return (len(values),) + shape_0

    @classmethod
    def _flatten(cls, values):
        result = []
        for v in values:
            if isinstance(v, (list, tuple)):
                result.extend(cls._flatten(v))
            else:
                result.append(v)
        return result

    @classmethod
    def from_list(cls, values):
        shape = cls._get_shape(values)
        buf = array("f", cls._flatten(values)).tobytes()
        return Tensor.from_bytes(shape, buf)

    def assign(self, values: list | tuple | bytes | memoryview):
        """
        Assign the given values to the tensor.
        """
        if isinstance(values, (list, tuple)):
            values = array("f", self._flatten(values)).tobytes()
        super().assign(values)

    def to_list(self, *, flatten: bool = False):
        """
        Return the values as a list of lists that represent the shape
        of the tensor.
        """
        v = super().to_list()
        return self._flatten(v) if flatten else v

    @classmethod
    def from_numpy(cls, v):
        """
        Create a tensor from a multi-dimensional NumPy array.
        """

        if np is None:
            raise Exception("numpy is not installed")

        mv = memoryview(
            np.ascontiguousarray(v, dtype=np.float32).reshape(-1)
        ).cast("B")

        return cls.from_bytes(v.shape, mv)

    def to_numpy(self):
        """
        Copy the tensor into a multi-dimensional NumPy array.
        """

        if np is None:
            raise Exception("numpy is not installed")

        mv = self.to_memoryview()
        shape = self.get_shape()
        return np.asarray(mv, dtype=np.float32).reshape(shape)
