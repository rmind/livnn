#
# Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
# All rights reserved.
#
# Use is subject to license terms, as specified in the LICENSE file.
#

from libc.string cimport memset
from libc.stdint cimport uint32_t
from libcpp cimport bool

from livnn.tensor_base cimport tensor_t, TensorBase
from livnn.dataset_base cimport dataset_t


cdef extern from "<livnn/nn.h>":
    ctypedef enum activation_id_t:
        FUNC_NONE
        FUNC_SIGMOID
        FUNC_TANH
        FUNC_SILU
        FUNC_RELU
        FUNC_LEAKY_RELU
        FUNC_SELU

    ctypedef enum lossfunc_id_t:
        L_NONE
        L_BINARY_CROSS_ENTROPY
        L_MEAN_SQUARED_ERROR

    ctypedef enum optimizer_id_t:
        OPTIM_NONE
        OPTIM_SGD
        OPTIM_ADAMW

    ctypedef enum weight_init_func_t:
        WI_NONE
        WI_LECUN_NORMAL
        WI_GLOROT_UNIFORM
        WI_KAIMING_NORMAL

    ctypedef struct weight_init_t:
        weight_init_func_t param_init

    ctypedef struct layer_spec_t:
        char *type
        char *label

        const weight_init_t *weight_init

        # Convolutional layer:
        unsigned kernel_size
        unsigned filters
        int padding
        unsigned stride

        # Linear:
        unsigned outputs

        # Batch normalization:
        float decay
        float epsilon
        bool force_stats_calc

        # Activation function:
        activation_id_t activation

        # Aggregations and scalar operations:
        char *operation
        float c

        # Loss function:
        lossfunc_id_t loss

    ctypedef struct layer_links_t:
        unsigned layer
        int links4[4]
        const int *links

    ctypedef struct optim_spec_t:
        optimizer_id_t algo
        float learning_rate
        float l2_reg_strength
        float sgd_momentum "sgd.momentum"
        float adamw_weight_decay "adamw.weight_decay"
        float adamw_beta1 "adamw.beta1"
        float adamw_beta2 "adamw.beta2"
        float adamw_epsilon "adamw.epsilon"
        bool adamw_coupled "adamw.coupled"

    ctypedef struct nn_spec_t:
        uint32_t flags
        unsigned input_width "input.width"
        unsigned input_height "input.height"
        unsigned input_channels "input.channels"
        unsigned training_batch_size "training.batch_size"
        unsigned training_epochs "training.epochs"
        optim_spec_t optimizer "training.optimizer"
        const layer_spec_t *layers
        size_t nlayers
        const layer_links_t *links
        size_t nlinks

    ctypedef struct nn_t
    ctypedef struct layer_t

    nn_t *nn_create(const nn_spec_t *)
    void nn_destroy(nn_t *)
    int nn_init(nn_t *, bool)

    int nn_load(nn_t *, const char *)
    int nn_save(nn_t *, const char *)

    int nn_run(nn_t *, tensor_t *)
    int nn_train(nn_t *, dataset_t *)

    int nn_feed_forward(nn_t *, layer_t *, tensor_t *)
    int nn_backprop(nn_t *, layer_t *, tensor_t *)

    layer_t *nn_lookup_layer(nn_t *, unsigned)
    const char *layer_get_label(const layer_t *)
    tensor_t *layer_get_output(const layer_t *)
    tensor_t *layer_get_gradient(const layer_t *, unsigned)
    tensor_t *layer_get_weights(const layer_t *, unsigned)
    tensor_t *layer_get_local_grads(const layer_t *, unsigned)

    ctypedef enum nn_err_t:
        NN_ERR_SUCCESS
        NN_ERR_FATAL
        NN_ERR_SYSTEM
        NN_ERR_INVALID

    nn_err_t nn_get_error(const nn_t *, const char **)
