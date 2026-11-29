/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Combined sigmoid and binary cross-entropy (BCE) loss.
 *
 * References:
 *
 *	Christopher M. Bishop, (2006),
 *	"Pattern Recognition and Machine Learning".
 *	Information Science and Statistics. Springer.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "nn_impl.h"
#include "tensor.h"
#include "layer.h"
#include "activation.h"
#include "utils.h"

typedef struct {
	activation_func_t	sigmoid_func;

	/* Variables for loss computation and backpropagation. */
	tensor_t *		in;
	bool			combined_loss;
} sigmoid_bce_layer_t;

static void *
sigmoid_bce_create(nn_t *, const layer_spec_t *)
{
	sigmoid_bce_layer_t *layer;
	const activation_func_map_t *fm_item;

	if ((layer = calloc(1, sizeof(sigmoid_bce_layer_t))) == NULL) {
		return NULL;
	}

	fm_item = activations_get_func(FUNC_SIGMOID);
	ASSERT(fm_item != NULL);
	layer->sigmoid_func = fm_item->activation_func;

	return layer;
}

static int
sigmoid_bce_init(void *, unsigned, const tensor_dims_t *in, tensor_dims_t *out)
{
	*out = *in;  // same dimensions
	return 0;
}

static void
sigmoid_bce_destroy(void *ctx)
{
	sigmoid_bce_layer_t *layer = ctx;
	free(layer);
}

__hot_func static int
sigmoid_bce_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *)
{
	sigmoid_bce_layer_t *layer = ctx;
	const size_t len = tensor_get_ivolume(in);
	vpu_addr_t v_in = tensor_get_vals(in);
	vpu_addr_t v_out = tensor_get_vals(out);

	ASSERT(len > 0);
	ASSERT(tensor_get_ivolume(out) == len);

	/*
	 * Sigmoid function:
	 *
	 *	σ(x) = 1 / (1 + e^(-x))
	 */
	layer->sigmoid_func(&v_in, &v_out, len);

	// Save the input.
	layer->in = in;
	return 0;
}

static fpnum_t
sigmoid_bce_compute_loss(void *ctx, tensor_t *scores,
    const fpnum_t *targets, tensor_t *grad)
{
	sigmoid_bce_layer_t *layer = ctx;
	tensor_t *in = layer->in;  // X ("logits")
	const fpnum_t * restrict x = tensor_map_vals(in);
	const size_t len = tensor_get_size(in);
	const size_t reduce = len;
	const fpnum_t * restrict p = tensor_map_vals(scores);
	fpnum_t * restrict grad_v = tensor_map_vals(grad);
	fpnum_t loss = 0;

	ASSERT(len == tensor_get_size(scores));

	/*
	 * Combined sigmoid and binary cross-entropy loss formula:
	 *
	 *	L = max(x, 0) - x·t + log(1 + e^(-|x|))
	 *
	 * Note: this is derived from standard BCE formula, where pᵢ
	 * is substituted with σ(x) i.e. the sigmoid formula and then
	 * whole expression is simplified.
	 */
	for (unsigned i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		const fpnum_t t_i = targets[i];

		loss += MAX(x_i, 0) - x_i * t_i + logf(1.0 + expf(-fabsf(x_i)));

		/*
		 * Derivative (Bishop, 2006, p. 205, eq. 4.88):
		 *
		 *	∂L/∂x = σ(x) - t
		 */
		grad_v[i] = (p[i] - t_i) / reduce;
	}
	loss /= reduce;

	// Indicate to sigmoid_bce_backprop() that the loss is combined.
	layer->combined_loss = true;
	return loss;
}

static int
sigmoid_bce_backprop(void *ctx, const layer_iter_t *,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *)
{
	sigmoid_bce_layer_t *layer = ctx;
	const size_t len __unused = tensor_get_size(upstream_grad);

	/*
	 * Must be used only in combined form.
	 * Reset the flag for diagnostic purposes (to detect a misuse).
	 */
	ASSERT(layer->combined_loss);
	layer->combined_loss = false;

	if (!downstream_grad) {
		return 0;
	}
	ASSERT(tensor_get_size(upstream_grad) == len);
	tensor_copy_from(downstream_grad, upstream_grad); // XXX: optimize
	return 0;
}

static void __constructor
sigmoid_bce_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "sigmoid-bce-loss",
		.create = sigmoid_bce_create,
		.destroy = sigmoid_bce_destroy,
		.init = sigmoid_bce_init,
		.forw_prop = sigmoid_bce_forward,
		.back_prop = sigmoid_bce_backprop,
		.compute_loss = sigmoid_bce_compute_loss
	};
	layer_ops_register(&ops);
}
