#
# Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
# All rights reserved.
#
# Use is subject to license terms, as specified in the LICENSE file.
#

import cython
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from typing import Optional
from enum import IntEnum, StrEnum

from libc.string cimport memcpy, memset
from libc.stdint cimport uintptr_t
from libc.errno cimport errno
from libcpp cimport bool

from os import strerror

from livnn.tensor_base cimport TensorBase
from livnn.tensor_base import TensorDims
from livnn.dataset_base cimport DatasetBase


class LivnnFatalError(Exception):
    pass


class LivnnSystemError(OSError):
    pass


class LivnnInvalidValueError(ValueError):
    pass


cdef inline void *pymalloc(size_t n) except NULL:
    cdef void *p = PyMem_Malloc(n)
    if p is NULL:
        raise MemoryError()
    return p


class LayerType(StrEnum):
    AGGREGATION = "aggregation"
    SCALAR = "scalar"
    CONCAT = "concat"
    CONV2D = "conv2d"
    LINEAR = "linear"
    BATCH_NORM = "batch-norm"
    ACTIVATION = "activation"
    MAX_POOL = "max-pool"
    AVG_POOL = "avg-pool"
    SOFTMAX_CCE_LOSS = "softmax-loss"
    SIGMOID_BCE_LOSS = "sigmoid-bce-loss"
    LOSS = "loss"


class WeightInitID(IntEnum):
    LECUN_NORMAL = WI_LECUN_NORMAL
    GLOROT_UNIFORM = WI_GLOROT_UNIFORM
    KAIMING_NORMAL = WI_KAIMING_NORMAL


@cython.final
cdef class ActivationID:
    SIGMOID = FUNC_SIGMOID
    TANH = FUNC_TANH
    SILU = FUNC_SILU
    RELU = FUNC_RELU
    LEAKY_RELU = FUNC_LEAKY_RELU
    SELU = FUNC_SELU


@cython.final
cdef class LossFuncID:
    BINARY_CROSS_ENTROPY = L_BINARY_CROSS_ENTROPY
    MEAN_SQUARED_ERROR = L_MEAN_SQUARED_ERROR


@cython.final
cdef class OptimizerID:
    SGD = OPTIM_SGD
    ADAMW = OPTIM_ADAMW


@cython.final
cdef class OptimSpec:
    cdef optim_spec_t spec

    def __cinit__(
        self,
        algo: int,
        learning_rate: Optional[float] = None,
        l2_reg_strength: Optional[float] = None,
        sgd_momentum: Optional[float] = None,
        adamw_weight_decay: Optional[float] = None,
        adamw_beta1: Optional[float] = None,
        adamw_beta2: Optional[float] = None,
        adamw_epsilon: Optional[float] = None,
        adamw_coupled: Optional[bool] = None,
    ):
        memset(&self.spec, 0, sizeof(optim_spec_t))
        self.spec.algo = algo

        if learning_rate is not None:
            self.spec.learning_rate = learning_rate

        if l2_reg_strength is not None:
            self.spec.l2_reg_strength = l2_reg_strength

        if sgd_momentum is not None:
            self.spec.sgd_momentum = sgd_momentum

        if adamw_weight_decay is not None:
            self.spec.adamw_weight_decay = adamw_weight_decay

        if adamw_beta1 is not None:
            self.spec.adamw_beta1 = adamw_beta1

        if adamw_beta2 is not None:
            self.spec.adamw_beta2 = adamw_beta2

        if adamw_epsilon is not None:
            self.spec.adamw_epsilon = adamw_epsilon

        if adamw_coupled is not None:
            self.spec.adamw_coupled = adamw_coupled

    cdef const optim_spec_t *getptr(self):
        return &self.spec


@cython.final
cdef class LayerSpec:
    cdef layer_spec_t spec
    cdef tensor_dims_t input_dims
    cdef weight_init_t weight_init
    cdef int index

    # Store copies
    cdef bytes _type
    cdef bytes _label
    cdef bytes _operation

    def __cinit__(
        self,
        type: str | LayerType,
        label: Optional[str] = None,
        input: Optional[TensorDims] = None,
        weight_init: Optional[WeightInitID] = None,
        kernel_size: Optional[int] = None,
        filters: Optional[int] = None,
        padding: Optional[int] = None,
        stride: Optional[int] = None,
        outputs: Optional[int] = None,
        decay: Optional[float] = None,
        epsilon: Optional[float] = None,
        force_stats_calc: Optional[bool] = None,
        activation: Optional[int] = None,
        operation: Optional[str] = None,
        c: Optional[float] = None,
        loss: Optional[int] = None,
    ):
        memset(&self.spec, 0, sizeof(layer_spec_t))
        self.index = -1

        if kernel_size is not None:
            self.spec.kernel_size = kernel_size

        if filters is not None:
            self.spec.filters = filters

        if padding is not None:
            self.spec.padding = padding

        if stride is not None:
            self.spec.stride = stride

        if outputs is not None:
            self.spec.outputs = outputs

        if decay is not None:
            self.spec.decay = decay

        if epsilon is not None:
            self.spec.epsilon = epsilon

        if force_stats_calc is not None:
            self.spec.force_stats_calc = force_stats_calc

        if activation is not None:
            self.spec.activation = activation

        if operation is not None:
            self._operation = str(operation).encode()
            self.spec.operation = self._operation

        if c is not None:
            self.spec.c = c

        if loss is not None:
            self.spec.loss = loss

        self._type = str(type).encode()
        self.spec.type = self._type

        if label:
            self._label = str(label).encode()
            self.spec.label = self._label

        if input is not None:
            # Input tensor dimensions (only for the input layers).
            channels, height, width = input
            self.input_dims.nchan = channels
            self.input_dims.height = height
            self.input_dims.width = width
            self.spec.input = &self.input_dims

        if weight_init is not None:
            memset(&self.weight_init, 0, sizeof(weight_init_t))
            self.weight_init.param_init = weight_init
            self.spec.weight_init = &self.weight_init

    def __dealloc__(self):
        ...

    cpdef set_index(self, index: int):
        self.index = index

    cdef const layer_spec_t *getptr(self):
        return &self.spec


@cython.final
cdef class NNSpec:

    cdef nn_spec_t spec
    cdef layer_spec_t *layers
    cdef layer_links_t *links
    cdef unsigned nlinks
    cdef object layers_ref
    cdef OptimSpec optim_ref

    def __cinit__(
        self,
        batch_size: int,
        epochs: int,
        optimizer: Optional[OptimSpec],
        layers: tuple[LayerSpec],
        links: tuple[tuple[LayerSpec, tuple[LayerSpec]]],
    ):
        memset(&self.spec, 0, sizeof(nn_spec_t))

        self.spec.batch_size = batch_size
        self.spec.epochs = epochs

        # Optimizer is optional (required only for training).
        if optimizer is not None:
            self.optim_ref = <OptimSpec?>optimizer  # acquire reference
            self.spec.optimizer = self.optim_ref.getptr()

        self._copy_graph(layers, links)
        self.layers_ref = layers  # acquire reference

    cdef int _copy_graph(
        self,
        layers: tuple[LayerSpec],
        links: tuple[tuple[LayerSpec, tuple[LayerSpec]]],
    ) except -1:
        #
        # Copy over the layers.
        #
        self.layers = <layer_spec_t *>pymalloc(
            len(layers) * sizeof(layer_spec_t)
        )
        for i, layer in enumerate(layers):
            nn_layer = <LayerSpec?>layer
            memcpy(&self.layers[i], nn_layer.getptr(), sizeof(layer_spec_t))

        #
        # Prepare the adjacency lists.
        #
        self.links = <layer_links_t *>pymalloc(
            len(links) * sizeof(layer_links_t)
        )
        memset(self.links, 0, len(links) * sizeof(layer_links_t))
        self.nlinks = len(links)

        #
        # Set the layer links; allocate and set the targets.  Note: keep
        # in order such that there would be no leaks after __dealloc__.
        #
        for i, (layer, targets) in enumerate(links):
            link_spec = <layer_links_t *>&self.links[i]
            link_spec.layer = layer

            link_indexes = <int *>pymalloc(len(targets) * sizeof(int))
            link_spec.links = link_indexes

            for j, target_idx in enumerate(targets):
                link_indexes[j] = target_idx

        self.spec.layers = self.layers
        self.spec.nlayers = len(layers)

        self.spec.links = self.links
        self.spec.nlinks = len(links)

        return 0

    def __dealloc__(self):
        for i in range(self.nlinks):
            link_spec = <layer_links_t *>&self.links[i]
            PyMem_Free(<void *><uintptr_t>link_spec.links)  # un-const
        PyMem_Free(self.links)
        PyMem_Free(self.layers)
        self.layers_ref = None  # release reference
        self.optim_ref = None  # release reference

    cdef nn_spec_t *getptr(self):
        return &self.spec


@cython.final
cdef class NN:

    ERROR_MAP = {
        NN_ERR_FATAL: LivnnFatalError,
        NN_ERR_SYSTEM: LivnnSystemError,
        NN_ERR_INVALID: LivnnInvalidValueError,
    }

    cdef nn_t *nn
    cdef NNSpec spec_ref

    def __cinit__(self, spec: NNSpec):
        self.spec_ref = <NNSpec?>spec
        self.nn = nn_create(self.spec_ref.getptr())
        if self.nn is NULL:
            raise OSError(errno, strerror(errno))

    def __dealloc__(self):
        if self.nn is not NULL:
            nn_destroy(self.nn)
        self.spec_ref = None  # release the reference

    cdef _throw_error(self):
        cdef const char *c_errmsg
        cdef bytes py_errmsg

        errcode = nn_get_error(self.nn, &c_errmsg)
        if errcode:
            py_errmsg = c_errmsg
            exc = self.ERROR_MAP.get(errcode) or RuntimeError
            raise exc(py_errmsg.decode("utf-8"))

        raise RuntimeError("unknown internal error")

    def init(self, *, training: bool = False):
        if nn_init(self.nn, training):
            return self._throw_error()

    def load(self, path: str):
        if nn_load(self.nn, path.encode()):
            return self._throw_error()

    def save(self, path: str):
        if nn_save(self.nn, path.encode()):
            return self._throw_error()

    def run(self, tensor: TensorBase):
        if nn_run(self.nn, tensor.ref):
            return self._throw_error()

    def train(self, dataset):
        cdef DatasetBase ds = <DatasetBase?>dataset
        if nn_train(self.nn, ds.get_obj()):
            return self._throw_error()

    cdef layer_t *get_layer(self, index: int):
        c_layer = nn_lookup_layer(self.nn, index)
        if c_layer is NULL:
            raise ValueError("invalid layer index")
        return c_layer

    def get_layer_label(self, layer: LayerSpec) -> str:
        c_layer = self.get_layer(layer.index)
        cdef bytes py_label = layer_get_label(c_layer)
        return py_label.decode("utf-8")

    def get_layer_output(
        self,
        layer: LayerSpec,
        cls: type
    ) -> TensorBase | None:
        c_layer = self.get_layer(layer.index)
        c_tensor = layer_get_output(c_layer)
        return TensorBase.from_tensor(cls, c_tensor)

    def get_layer_gradient(
        self,
        layer: LayerSpec,
        cls: type,
        edge_layer: Optional[LayerSpec] = None,
    ) -> TensorBase | None:
        c_layer = self.get_layer(layer.index)
        edge_layer_idx = edge_layer.index if edge_layer else <unsigned>(-1)
        c_tensor = layer_get_gradient(c_layer, edge_layer_idx)
        return TensorBase.from_tensor(cls, c_tensor) if c_tensor else None

    def get_layer_weights_param(
        self,
        layer: LayerSpec,
        cls: type,
        param_id: int
    ) -> TensorBase | None:
        c_layer = self.get_layer(layer.index)
        c_tensor = layer_get_weights(c_layer, param_id)
        return TensorBase.from_tensor(cls, c_tensor) if c_tensor else None

    def get_layer_local_grad(
        self,
        layer: LayerSpec,
        cls: type,
        param_id: int
    ) -> TensorBase | None:
        c_layer = self.get_layer(layer.index)
        c_tensor = layer_get_local_grads(c_layer, param_id)
        return TensorBase.from_tensor(cls, c_tensor) if c_tensor else None

    def forward(self, layer: LayerSpec, tensor: TensorBase):
        c_layer = self.get_layer(layer.index)
        if nn_feed_forward(self.nn, c_layer, tensor.ref):
            return self._throw_error()

    def backprop(self, layer: LayerSpec, tensor: TensorBase):
        c_layer = self.get_layer(layer.index)
        if nn_backprop(self.nn, c_layer, tensor.ref):
            return self._throw_error()
