/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Activation functions and their gradients.
 *
 * They are provided as a "pseudo" layer.
 *
 * References:
 *
 *	Vinod Nair, Geoffrey E. Hinton, (2010), "Rectified Linear Units
 *	Improve Restricted Boltzmann Machines".
 *	https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf
 *
 *	Xavier Glorot, Antoine Bordes, Yoshua Bengio, (2001),
 *	"Deep Sparse Rectifier Neural Networks".
 *	http://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf
 *
 *	Günter Klambauer et al, (2017), "Self-Normalizing Neural Networks".
 *	https://arxiv.org/abs/1706.02515
 */

#include <stdio.h>

#include "nn_impl.h"
#include "activation.h"
#include "layer.h"
#include "tensor.h"
#include "utils.h"

typedef struct {
	activation_func_t	activation_func;
	activation_func_t	grad_func;
	activation_id_t		id;
	nn_t *			nn;

	struct {
		/* Variables saved for backpropagation. */
		tensor_t *	in;
	} backprop;
} activation_layer_t;

/*
 * activation_create: new activation layer; assign the functions.
 */
static void *
activation_create(nn_t *nn, const layer_spec_t *spec)
{
	const activation_func_map_t *fm_item;
	activation_layer_t *layer;

	if (spec->activation == FUNC_NONE || spec->activation >= _FUNC_COUNT) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "invalid activation function", NULL);
		return NULL;
	}
	if ((fm_item = activations_get_func(spec->activation)) == NULL) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "unsupported activation function", NULL);
		return NULL;
	}
	if ((layer = calloc(1, sizeof(activation_layer_t))) == NULL) {
		return NULL;
	}
	layer->nn = nn;
	layer->id = spec->activation;
	layer->activation_func = fm_item->activation_func;
	layer->grad_func = fm_item->grad_func;
	return layer;
}

static int
activation_init(void *, unsigned, const tensor_dims_t *in, tensor_dims_t *out)
{
	*out = *in;  // same dimensions
	return 0;
}

/*
 * Activation: feed forward and backprop.
 */

__hot_func static int
activation_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *)
{
	activation_layer_t *layer = ctx;
	const size_t len = tensor_get_size(in);
	vpu_addr_t v_in = tensor_get_vals(in);
	vpu_addr_t v_out = tensor_get_vals(out);

	ASSERT(tensor_get_size(out) == len);
	layer->activation_func(&v_in, &v_out, len);

	if (nn_backprop_enabled(layer->nn)) {
		layer->backprop.in = in;
	}
	return 0;
}

static int
activation_backprop(void *ctx, const layer_iter_t *,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *)
{
	const activation_layer_t *layer = ctx;
	tensor_t *in = layer->backprop.in;  // X
	const size_t len = tensor_get_size(upstream_grad);
	vpu_addr_t v_in = tensor_get_vals(in);
	vpu_addr_t v_grad;

	if (!downstream_grad) {
		// Such network wouldn't make sense, but handle gracefully.
		return 0;
	}
	ASSERT(tensor_eq_dims(&downstream_grad->dims, &in->dims));
	ASSERT(tensor_get_size(downstream_grad) == len);

	// Just copy over ∂L/∂O, as it will be multiplied by the derivative.
	tensor_copy_from(downstream_grad, upstream_grad);
	v_grad = tensor_get_vals(downstream_grad);
	layer->grad_func(&v_in, &v_grad, len);
	return 0;
}

static void
activation_symbolic_descr(const void *ctx, FILE *fp)
{
	const activation_layer_t *layer = ctx;
	const char *func_names[] = {
		[FUNC_SIGMOID]		= "Sigmoid",
		[FUNC_TANH]		= "Tanh",
		[FUNC_SILU]		= "SiLU",
		[FUNC_RELU]		= "ReLU",
		[FUNC_LEAKY_RELU]	= "Leaky-ReLU",
		[FUNC_SELU]		= "SELU",
	};
	fprintf(fp, "%s", func_names[layer->id]);
}

static void __constructor
activation_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "activation",
		.create = activation_create,
		.init = activation_init,
		.forw_prop = activation_forward,
		.back_prop = activation_backprop,
		.get_symbolic_descr = activation_symbolic_descr,
	};
	layer_ops_register(&ops);
}
