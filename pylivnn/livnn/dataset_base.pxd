#
# Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
# All rights reserved.
#
# Use is subject to license terms, as specified in the LICENSE file.
#

from livnn.tensor_base cimport tensor_t, tensor_dims_t


cdef extern from "<livnn/dataset.h>":
    ctypedef struct dataset_t
    ctypedef struct dataset_batch_t

    ctypedef enum targets_repr_t:
        DS_TARGETS_IDX
        DS_TARGETS_VEC

    ctypedef struct targets_val_t:
        targets_repr_t repr
        unsigned idx
        const float *vec

    dataset_t *dataset_create(unsigned, const tensor_dims_t *, unsigned)
    void dataset_destroy(dataset_t *)

    int dataset_add_item(dataset_t *, const float *, const size_t,
                         const targets_val_t *)
    int dataset_complete(dataset_t *, unsigned)


cdef class DatasetBase:
    cdef dataset_t *ds
    cdef unsigned batch_size
    cdef tensor_dims_t dims
    cdef size_t item_size
    cdef unsigned target_count

    cdef dataset_t *get_obj(self)
