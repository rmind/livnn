/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Loss layer: provides a loss function.
 *
 * Loss function (also known as cost, error or objective function) is a
 * measure of how good the model's prediction is on a particular class.
 * If the value is closer to zero, then it means that the prediction is
 * more accurate.  If the value is high, then the prediction is off.
 * Loss is normally calculated over the entire mini-batch.
 *
 * Important notes
 *
 *	- Loss functions are generally not viewed as a layer per se, but
 *	implementing them as a layer simplifies some application design.
 *
 *	- Combining the last layer, e.g. Softmax, together with the loss
 *	function computation provides greater numerical stability (as the
 *	combined formulas can be simplified).  Therefore, some other layers
 *	may provide the built-in loss function, without the involvement of
 *	this layer.
 *
 * Terminology notes:
 *
 *	- Loss function is also known in literature as cost, error or
 *	objective function.
 *
 *	- Logits, in the context of ML, represent raw (i.e. not normalized
 *	in any way) and often unbounded outputs of a model.  In NNs, it is
 *	basically the output of the last layer (before the loss function).
 *
 *	- Multi-class classification: each sample (item) can belong to only
 *	one of the C classes.
 *
 *	- Multi-label classification: each sample can belong to more than
 *	one class.
 */

#include <stdio.h>
#include <math.h>

#include "nn_impl.h"
#include "tensor.h"
#include "layer.h"
#include "layerops.h"
#include "mathsubr.h"
#include "utils.h"

typedef fpnum_t (*loss_func_t)(const fpnum_t * restrict,
    const fpnum_t * restrict, const unsigned, fpnum_t * restrict);

typedef struct {
	lossfunc_id_t		id;
	loss_func_t		loss_func;
} loss_layer_t;

static void *
loss_create(nn_t *nn, const layer_spec_t *spec)
{
	loss_layer_t *layer;

	if (spec->loss == L_NONE || spec->loss >= _L_FUNC_COUNT) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "invalid loss function", NULL);
		return NULL;
	}
	if ((layer = calloc(1, sizeof(loss_layer_t))) == NULL) {
		return NULL;
	}
	layer->id = spec->loss;

	switch (spec->loss) {
	case L_MEAN_SQUARED_ERROR:
		layer->loss_func = mean_squared_error;
		break;
	case L_BINARY_CROSS_ENTROPY:
		layer->loss_func = binary_cross_entropy;
		break;
	default:
		abort();
	}
	return layer;
}

static int
loss_init(void *, unsigned, const tensor_dims_t *in, tensor_dims_t *out)
{
	*out = *in;  // same dimensions
	return 0;
}

__hot_func static int
loss_forward(void *, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *)
{
	ASSERT(tensor_get_size(in) == tensor_get_size(out));
	tensor_copy_from(out, in);  // XXX: optimize
	return 0;
}

static int
loss_backprop(void *, const layer_iter_t *,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *)
{
	ASSERT(tensor_get_size(upstream_grad) == tensor_get_size(downstream_grad));
	tensor_copy_from(downstream_grad, upstream_grad);  // XXX: optimize
	return 0;
}

static fpnum_t
loss_compute(void *ctx, layer_t *, tensor_t *scores, const fpnum_t *targets,
    tensor_t *grad)
{
	const loss_layer_t *layer = ctx;
	const unsigned nitems = tensor_get_size(scores);
	const fpnum_t *predictions = tensor_map_vals(scores);
	fpnum_t *grad_v = tensor_map_vals(grad);

	/*
	 * Loss is generally calculated over the entire mini-batch.
	 */
	ASSERT(nitems == tensor_get_size(grad));
	return layer->loss_func(predictions, targets, nitems, grad_v);
}

static void
loss_symbolic_descr(const void *ctx, FILE *fp)
{
	const loss_layer_t *layer = ctx;
	const char *func_names[] = {
		[L_MEAN_SQUARED_ERROR] = "mean-squared-error",
		[L_BINARY_CROSS_ENTROPY] = "binary-cross-entropy",
	};
	fprintf(fp, "%s", func_names[layer->id]);
}

static void __constructor
loss_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "loss",
		.create = loss_create,
		.init = loss_init,
		.forw_prop = loss_forward,
		.back_prop = loss_backprop,
		.compute_loss = loss_compute,
		.get_symbolic_descr = loss_symbolic_descr,
	};
	layer_ops_register(&ops);
}
