#
# Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
# All rights reserved.
#
# Use is subject to license terms, as specified in the LICENSE file.
#

cdef extern from "<livnn/tensor.h>":
    ctypedef struct tensor_dims_t:
        unsigned nchan
        unsigned height
        unsigned width
    ctypedef struct tensor_t

    tensor_t *tensor_create_n(unsigned, unsigned, unsigned, unsigned)
    tensor_t *tensor_create(unsigned, const tensor_dims_t *)
    void tensor_destroy(tensor_t *)

    unsigned tensor_get_dims(const tensor_t *, tensor_dims_t *)
    size_t tensor_get_nbytes(const tensor_t *)

    float *tensor_map_vals(tensor_t *)
    void tensor_map_release(tensor_t *)

    void tensor_copyin(tensor_t *, const float *)
    void tensor_copyout(tensor_t *, float *)


cdef class TensorBase:
    cdef unsigned batch_size
    cdef tensor_dims_t dims
    cdef tensor_t *ref  # reference (never NULL)
    cdef tensor_t *tensor  # owned object (may be NULL)
    cdef size_t nbytes
    cdef float *buf
    cdef bool mapped

    cdef int _tensor_sync(self) except -1

    @staticmethod
    cdef TensorBase from_tensor(type, tensor_t *)

    @staticmethod
    cdef TensorBase from_mem(type, const unsigned, const unsigned,
                             const unsigned, const unsigned,
                             const float *, const size_t)

    cdef list _get_buf_row_at(self, size_t, size_t, size_t)
