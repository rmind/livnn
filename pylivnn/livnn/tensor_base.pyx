#
# Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
# All rights reserved.
#
# Use is subject to license terms, as specified in the LICENSE file.
#

from cpython.mem cimport PyMem_Malloc, PyMem_Free
from cpython.buffer cimport PyBuffer_FillInfo
from functools import reduce

# Tensor item dimensions: (channels, height, width).
TensorDims = tuple[int, int, int]


cdef inline void *pymalloc(size_t n) except NULL:
    cdef void *p = PyMem_Malloc(n)
    if p is NULL:
        raise MemoryError()
    return p


cdef class TensorBase:

    @staticmethod
    cdef TensorBase from_tensor(type cls, tensor_t *t):
        """
        Create a tensor object from the tensor reference.
        """

        cdef TensorBase self = TensorBase .__new__(cls)
        self.batch_size = tensor_get_dims(t, &self.dims)
        self.nbytes = tensor_get_nbytes(t)
        self.ref = t
        return self

    @staticmethod
    cdef TensorBase from_mem(
        type cls,
        const unsigned batch_size,
        const unsigned c,
        const unsigned h,
        const unsigned w,
        const float *vals,
        const size_t n
    ):
        """
        Create a tensor object using a C memory buffer.
        """

        cdef TensorBase self = TensorBase .__new__(cls)
        self.tensor = tensor_create_n(batch_size, c, h, w)
        if self.tensor is NULL:
            raise MemoryError

        self.batch_size = tensor_get_dims(self.tensor, &self.dims)
        self.nbytes = tensor_get_nbytes(self.tensor)
        if self.nbytes != n:
            raise ValueError("tensor dimensions and buffer size mismatch")

        tensor_copyin(self.tensor, vals)
        self.ref = self.tensor
        return self

    @classmethod
    def from_bytes(
        cls,
        tuple shape,
        const unsigned char[::1] buf
    ) -> TensorBase:
        """
        Create a tensor object from a Python memory object.
        """

        if not isinstance(shape, tuple):
            raise ValueError("tensor parameter `shape' must be a tuple")
        if not all(isinstance(x, int) for x in shape):
            raise ValueError("tensor shape must be represented in integers")
        if not all(x > 0 for x in shape):
            raise ValueError("tensor shape cannot be zero or negative")
        if len(shape) != 4:
            raise ValueError("tensor shape must be 4-dimensional (B, C, H, W)")
        if reduce(lambda a, x: a * x, shape) * sizeof(float) != len(buf):
            raise ValueError(
                "tensor shape does not match the buffer size "
                f"({shape} for length {len(buf)})"
            )
        batch_size, c, h, w = shape
        c_bufp = <const float *>&buf[0]
        return TensorBase.from_mem(cls, batch_size, c, h, w, c_bufp, len(buf))

    def __dealloc__(self):
        #
        # Note on from_tensor() case: tensor_map_release() must not be
        # called as the mapping is global and will get released on tensor
        # destruction by the owner.
        #
        if self.buf and not self.mapped:
            PyMem_Free(self.buf)
        if self.tensor:
            tensor_destroy(self.tensor)

    cdef int _tensor_sync(self) except -1:
        # If mapped - nothing to do.
        if self.buf is not NULL and self.mapped:
            return 0

        if self.buf is NULL:
            # Attempt to memory-map.
            self.buf = tensor_map_vals(self.ref)
            if self.buf is not NULL:
                self.mapped = True
                return 0  # done

            # Allocate a buffer for copying.
            self.buf = <float *>pymalloc(self.nbytes)
            if self.buf is NULL:
                raise MemoryError

        tensor_copyout(self.ref, self.buf)
        return 0

    def __getbuffer__(self, Py_buffer *view, int flags):
        self._tensor_sync()
        PyBuffer_FillInfo(view, self, self.buf, self.nbytes, 1, flags)

    def to_memoryview(self):
        return memoryview(self).cast('f')

    def get_shape(self) -> tuple:
        """
        Return the shape of the tensor.
        """
        return (
            self.batch_size,
            self.dims.nchan,
            self.dims.height,
            self.dims.width,
        )

    def assign(self, const unsigned char[::1] buf):
        """
        Assign the given values to the tensor.
        """
        if self.nbytes != <size_t>len(buf):
            raise ValueError("tensor dimensions and buffer size mismatch")
        c_bufp = <const float *>&buf[0]
        if not self.ref:
            raise RuntimeError("tensor is not initialized")
        tensor_copyin(self.ref, c_bufp)

    cdef list _get_buf_row_at(self, size_t i, size_t j, size_t k):
        base_off = (i * self.dims.nchan + j) * self.dims.height + k
        start = base_off * self.dims.width
        end = (base_off + 1) * self.dims.width
        return [self.buf[off] for off in range(start, end)]

    def to_list(self):
        """
        Return the values as a list of lists that represent the shape
        of the tensor.
        """

        self._tensor_sync()
        return [
            [
                [
                    self._get_buf_row_at(i, j, k)
                    for k in range(self.dims.height)
                ]
                for j in range(self.dims.nchan)
            ]
            for i in range(self.batch_size)
        ]
