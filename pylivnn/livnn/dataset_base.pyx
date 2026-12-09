#
# Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
# All rights reserved.
#
# Use is subject to license terms, as specified in the LICENSE file.
#

import cython
from libc.string cimport memset
from array import array


@cython.final
cdef class DatasetItem:
    cdef const float *_values
    cdef size_t nitems
    cdef targets_val_t _targets
    cdef size_t vec_len

    cdef const float[::1] v_ref
    cdef const float[::1] t_ref

    def __cinit__(self, values, targets):
        memset(&self._targets, 0, sizeof(targets_val_t))
        self.v_ref = DatasetItem.to_float_ptr(values)
        self.nitems = len(self.v_ref)
        self._values = &self.v_ref[0]

        if not isinstance(targets, int):
            self.t_ref = DatasetItem.to_float_ptr(targets)
            self.vec_len = len(self.t_ref)
            self._targets.repr = DS_TARGETS_VEC
            self._targets.vec = &self.t_ref[0]
        else:
            self._targets.repr = DS_TARGETS_IDX
            self._targets.idx = targets

    @staticmethod
    cdef const float[::1] to_float_ptr(obj):
        if not obj or len(obj) == 0:
            raise ValueError("no values given (or zero length data)")
        if isinstance(obj, (bytes, bytearray, memoryview)):
            return memoryview(obj).cast('B').cast('f')
        if isinstance(obj, (list, tuple)):
            return array('f', obj)
        raise TypeError(
            "expected list, tuple, bytes or memoryview, "
            f"got {type(obj).__name__}"
        )

    def __dealloc__(self):
        ...

    def __len__(self):
        return self.nitems

    @property
    def values(self):
        return [self._values[i] for i in range(self.nitems)]

    @property
    def targets(self):
        if self._targets.repr == DS_TARGETS_VEC:
            return [self._targets.vec[i] for i in range(self.vec_len)]
        return self._targets.idx


cdef class DatasetBase:

    def __cinit__(
        self,
        shape: tuple[int, int, int, int],
        target_count: int,
    ):
        if not isinstance(shape, tuple):
            raise ValueError("parameter `shape' must be a tuple")
        if not all(isinstance(x, int) for x in shape):
            raise ValueError("shape must be represented in integers")
        if not all(x > 0 for x in shape):
            raise ValueError("shape cannot be zero or negative")
        if len(shape) != 4:
            raise ValueError("shape must be 4-dimensional (B, C, H, W)")

        self.items = []
        self.target_count = target_count

        (
            self.batch_size,
            self.dims.nchan,
            self.dims.height,
            self.dims.width,
        ) = shape

        self.item_size = self.dims.nchan * self.dims.height * self.dims.width

        self.ds = dataset_create(self.batch_size, &self.dims, target_count)
        if self.ds is NULL:
            raise MemoryError

    def __dealloc__(self):
        if self.ds:
            dataset_destroy(self.ds)

    def __len__(self):
        return len(self.items)

    def add(self, item: DatasetItem):
        """
        Add an item to the dataset.
        """

        if not isinstance(item, DatasetItem):
            raise ValueError("item must be of type DatasetItem")
        if <size_t>len(item) != self.item_size:
            raise ValueError(
                f"item dimensions mismatch, expecting {self.item_size} "
                f"elements, but got {len(item)}"
            )

        targets = item.targets
        if isinstance(targets, int):
            if <size_t>targets >= self.target_count:
                raise ValueError(
                    f"item target index {targets} exceeds the "
                    f"target count {self.target_count}"
                )
        else:
            if <size_t>len(targets) != self.target_count:
                raise ValueError(
                    f"item target vector size is {len(targets)}, "
                    f"but the target count is {self.target_count}"
                )

        # Finally, add the item.
        nbytes = item.nitems * sizeof(float)
        dataset_add_item(self.ds, item._values, nbytes, &item._targets)
        self.items.append(item)

    def get_items(self) -> list[DatasetItem]:
        return self.items

    cdef dataset_t *get_obj(self):
        if dataset_complete(self.ds, 0) == -1:
            raise MemoryError
        return self.ds
