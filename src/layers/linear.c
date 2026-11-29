/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Linear / fully-connected layer.
 *
 * This layer performs a linear transformation to the input vector
 * using the weights.
 *
 * The input generally has to be _flattened_ i.e. all multi-dimensional
 * features have to be converted into a one-dimensional vector (preserving
 * only the number of batch items).
 *
 * References:
 *
 *	David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams, (1986),
 *	"Learning internal representations by error propagation".
 *	https://dl.acm.org/doi/10.5555/104279.104293
 */

#include <stdio.h>
#include <stdlib.h>

#include "nn_impl.h"
#include "tensor.h"
#include "layer.h"
#include "vector.h"
#include "utils.h"

typedef struct {
	nn_t *		nn;
	unsigned	outputs;

	struct {
		/* Variables saved for backpropagation. */
		tensor_t *	in;
		weights_t *	w;
	} backprop;
} linear_layer_t;

static void *
linear_create(nn_t *nn, const layer_spec_t *spec)
{
	linear_layer_t *layer;

	if (!spec->outputs) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "invalid number of outputs", NULL);
		return NULL;
	}

	if ((layer = calloc(1, sizeof(linear_layer_t))) == NULL) {
		return NULL;
	}
	layer->nn = nn;
	layer->outputs = spec->outputs;
	return layer;
}

static weights_spec_t
linear_calc_params(const void *ctx, const tensor_dims_t *in)
{
	const linear_layer_t *layer = ctx;
	const size_t inputs = in->nchan * in->height * in->width;

	/*
	 * Linear layer, for n inputs and m outputs, there are
	 * n * m weights.  Also, add a bias for each output unit.
	 *
	 * Total number of parameters: (n + 1) * m
	 */
	return (weights_spec_t){
		.sizes = {
			[W_PARAM_WEIGHTS] = inputs * layer->outputs,
			[W_PARAM_BIAS] = layer->outputs,
		},
	};
}

static int
linear_init(void *ctx, unsigned, const tensor_dims_t *, tensor_dims_t *out)
{
	linear_layer_t *layer = ctx;

	/*
	 * Linear layer produces one-dimensional output.
	 * We choose to represent the output as [B, 1, H, 1] tensor,
	 * where H is the number of outputs.
	 */
	out->width = 1;
	out->height = layer->outputs;
	out->nchan = 1;
	return 0;
}

/*
 * linear_forward: linear layer feed-forward.  Fundamentally, it is just
 * a matrix multiplication with a bias addition:
 *
 *     O = X . Y + B
 */
__hot_func static int
linear_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *wp)
{
	linear_layer_t *layer = ctx;
	const size_t x_vol = tensor_get_ivolume(in);
	const weights_param_t w = weights_get(wp, W_PARAM_WEIGHTS);
	const weights_param_t b = weights_get(wp, W_PARAM_BIAS);
	const matrix_t w_m = {
		.rows = layer->outputs,
		.columns = x_vol,
		.values = w.values,
	};

	if (matrix_size(&w_m) != w.size) {
		nn_decl_errx(layer->nn, NN_ERR_INVALID,
		    "mismatching sizes of the input tensor (%zu) and "
		    "weights (%zu)", matrix_size(&w_m), w.size);
		return -1;
	}
	ASSERT(tensor_get_ivolume(out) == layer->outputs);
	ASSERT(b.size == 0 || b.size == layer->outputs);

	for (unsigned item = 0; item < in->batch_size; item++) {
		vpu_addr_t v_out = tensor_get_item(out, item);
		const matrix_t in_m = {
			.rows = x_vol,
			.columns = 1,
			.values = tensor_get_item(in, item),
		};
		matrix_t out_m = {
			.rows = layer->outputs,
			.columns = 1,
			.values = v_out,
		};
		int ret __unused;

		/*
		 * Matrix dot product will produce:
		 *
		 * MxK (A) . KxN (B) => MxN (C)
		 */
		ret = vec_matmul(&w_m, &in_m, &out_m, MATRIX_DEF);
		ASSERT(ret == 0);

		/*
		 * Add bias.  Note: b.size = 0, if disabled.
		 */
		vec_xadd(&v_out, &b.values, b.size);

		vpu_flush();
	}

	if (nn_backprop_enabled(layer->nn)) {
		/* Save the inputs for backpropagation. */
		layer->backprop.in = in;
		layer->backprop.w = wp;
	}
	return 0;
}

/*
 * linear_backprop: backpropagation of the linear layer.
 *
 * Definition of the derivatives on the matrix multiplications:
 *
 *      ∂L     ∂L                 ∂L             ∂L
 *      ——  =  ——  ·  X.T    ;    ——  =  W.T  ·  ——
 *      ∂W     ∂O                 ∂X             ∂O
 *
 * For detailed derivation, see e.g.:
 *
 *	Justin Johnson, (2017), "Backpropagation for a Linear Layer".
 *	Stanford's CS231n course (19 April 2017).
 *	https://cs231n.stanford.edu/handouts/linear-backprop.pdf
 */
static int
linear_backprop(void *ctx, const layer_iter_t *,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *grads)
{
	linear_layer_t *layer = ctx;
	tensor_t *x = layer->backprop.in;  // X (original input)
	weights_param_t w = weights_get(layer->backprop.w, W_PARAM_WEIGHTS);
	weights_param_t w_grad = weights_get(grads, W_PARAM_WEIGHTS);
	weights_param_t b_grad = weights_get(grads, W_PARAM_BIAS);
	const size_t dl_vol = tensor_get_ivolume(upstream_grad);

	ASSERT(dl_vol == layer->outputs);
	ASSERT(tensor_get_ivolume(downstream_grad) == tensor_get_ivolume(x));

	for (unsigned item = 0; item < upstream_grad->batch_size; item++) {
		vpu_addr_t dl = tensor_get_item(upstream_grad, item);
		const matrix_t dl_m = {
			// Reshape: ∂L/∂O is a column vector.
			.rows = dl_vol,
			.columns = 1,
			.values = dl,
		};
		const matrix_t x_m = {
			// Flatten: input X is a single vector.
			.rows = tensor_get_ivolume(x),
			.columns = 1,
			.values = tensor_get_item(x, item),
		};
		const matrix_t w_m = {
			// Reshape W into layer outputs.
			.rows = layer->outputs,
			.columns = w.size / layer->outputs,
			.values = w.values,
		};
		matrix_t dw_m = {
			/*
			 * ∂L/∂W buffer.  Optimization: use the accumulator
			 * buffer, except for the very first batch item.
			 */
			.rows = dl_m.rows,
			.columns = x_m.rows,
			.values = item ?
			    weights_get_accbuf(grads, W_PARAM_WEIGHTS) :
			    weights_get_values(grads, W_PARAM_WEIGHTS),

		};
		int ret __unused;

		/* Calculating the ∂L/∂W derivative. */
		ret = vec_matmul(&dl_m, &x_m, &dw_m, MATRIX_B_T);
		ASSERT(ret == 0);
		if (item) {
			ASSERT(matrix_size(&dw_m) == w_grad.size);
			vec_xadd(&w_grad.values, &dw_m.values, w_grad.size);
		}

		/* Calculating the ∂L/∂B derivative. */
		vec_xadd(&b_grad.values, &dl, dl_vol);

		/*
		 * Calculating the ∂L/∂X derivative.
		 *
		 * Reminder: the downstream gradient ∂L/∂X has the same shape
		 * as the input X and is allocated by the layer interface.
		 */
		if (downstream_grad) {
			matrix_t dx_m = {
				// Reshape
				.rows = tensor_get_ivolume(downstream_grad),
				.columns = 1,
				.values = tensor_get_item(downstream_grad, item),
			};
			ret = vec_matmul(&w_m, &dl_m, &dx_m, MATRIX_A_T);
			ASSERT(ret == 0);
		}

		vpu_flush();
	}
	return 0;
}

static void __constructor
linear_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "linear",
		.flags = LI_GRADS_ACCBUF,
		.create = linear_create,
		.destroy = NULL,  // free()
		.init = linear_init,
		.calc_params = linear_calc_params,
		.forw_prop = linear_forward,
		.back_prop = linear_backprop,
	};
	layer_ops_register(&ops);
}
