/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Combined softmax and cross-entropy loss.
 *
 * Terminology
 *
 *	- Softmax is a function which converts raw i.e. not normalized
 *	inputs (the so called "logits") to a probability distribution.
 *
 *	- Cross-entropy loss measures the difference between a model's
 *	predictions and the truth.  In this context, we refer to the
 *	*categorical* cross-entropy (CCE) loss (also called *multi-class*
 *	cross-entropy).  It is also described as a negative log likelihood.
 *
 *	- Combining softmax and cross-entropy loss provides greater
 *	numerical stability and is also faster to compute.  The combination
 *	of the two is referred to as "softmax loss" (although in some
 *	literature it's collectively called as "softmax").
 *
 * References:
 *
 *	Christopher M. Bishop, (1995), "Neural Networks for Pattern
 *	Recognition". Oxford: Clarendon Press.
 *
 *	Pierre Blanchard, Desmond J. Higham, Nicholas J. Higham, (2019),
 *	"Accurately computing the log-sum-exp and softmax functions".
 *	https://arxiv.org/pdf/1909.03469.pdf
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <limits.h>

#include "nn_impl.h"
#include "tensor.h"
#include "layer.h"
#include "layerops.h"
#include "mathsubr.h"
#include "utils.h"

typedef struct {
	/* Variables for loss computation and backpropagation. */
	fpnum_t *	log_sum_exp;
	bool		combined_loss;
} softmax_layer_t;

static void *
softmax_create(nn_t *, const layer_spec_t *)
{
	softmax_layer_t *layer;

	if ((layer = calloc(1, sizeof(softmax_layer_t))) == NULL) {
		return NULL;
	}
	return layer;
}

static int
softmax_init(void *ctx, unsigned batch_size,
    const tensor_dims_t *in, tensor_dims_t *out)
{
	softmax_layer_t *layer = ctx;

	// Same dimensions
	*out = *in;

	layer->log_sum_exp = calloc(batch_size, sizeof(fpnum_t));
	if (!layer->log_sum_exp) {
		return -1;
	}
	return 0;
}

static void
softmax_destroy(void *ctx)
{
	softmax_layer_t *layer = ctx;
	free(layer->log_sum_exp);
	free(layer);
}

/*
 * softmax: converts a given vector of n numbers into a probability
 * distribution of n possible outcomes; in other words, it squashes the
 * input to a vector of values between 0.0 and 1.0 which sum to one.
 *
 * Note: this implementation is adjusted to provide numerical stability
 * and in literature is sometimes referred to as _stable_ softmax.
 */
fpnum_t
softmax(const fpnum_t * restrict x, unsigned n, fpnum_t * restrict w)
{
	/*
	 * See Blanchard (2019), "Algorithm 4.1", page 9.
	 */
	unsigned k = 0;
	double xmax = -DBL_MAX;
	double sum;

	// Get the maximum value and its index.
	for (unsigned i = 0; i < n; i++) {
		const double val = x[i];

		if (val > xmax) {
			xmax = val;
			k = i;
		}
	}

	sum = 0;
	for (unsigned i = 0; i < n; i++) {
		// Shift the values, so that the highest number is 0.
		w[i] = exp(x[i] - xmax);
		sum += w[i] * !!(i != k);  // add if i != k
	}
	for (unsigned i = 0; i < n; i++) {
		w[i] = w[i] / (1 + sum);
	}

	return xmax + log1p(sum);  // log-sum-exp
}

__hot_func static int
softmax_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *)
{
	softmax_layer_t *layer = ctx;
	const size_t len = tensor_get_ivolume(in);

	ASSERT(len > 0);
	ASSERT(tensor_get_ivolume(out) == len);

	/*
	 * Convert the so called "logits" into probabilities.
	 */
	for (unsigned item = 0; item < in->batch_size; item++) {
		const fpnum_t *in_v = tensor_map_item(in, item);
		fpnum_t *out_v = tensor_map_item(out, item);

		// Save the log-sum-exp for loss computation.
		layer->log_sum_exp[item] = softmax(in_v, len, out_v);
	}
	return 0;
}

/*
 * softmax_compute_loss: combined softmax and categorical cross-entropy loss.
 *
 * Predictions must be the probability distributions summing to 1.0, while
 * the targets must be one-hot encoded vectors (i.e. matching classes marked
 * with 1, while the others marked with 0).  Typically used with softmax for
 * multi-class classification, i.e. when there are C classes and C > 2.
 *
 * Formulas (Bishop, 1995, p. 237, eq. 6.148 and 6.163):
 *
 *	L = -Σᵢ tᵢ log(pᵢ)
 *	∂L/∂p = pᵢ - tᵢ
 */
static fpnum_t
softmax_compute_loss(void *ctx, layer_t *l, tensor_t *scores,
    const fpnum_t *targets, tensor_t *grad)
{
	softmax_layer_t *layer = ctx;
	const fpnum_t * restrict predictions = tensor_map_vals(scores);
	fpnum_t * restrict grad_v = tensor_map_vals(grad);
	fpnum_t reduce, loss;
	size_t blen, len;
	tensor_t *x;

	/*
	 * X ("logits").
	 */
	if ((x = layer_get_x(l)) == NULL) {
		return -1;
	}
	len = tensor_get_size(x);
	ASSERT(len == tensor_get_size(scores));
	ASSERT(len == tensor_get_size(grad));
	blen = tensor_get_ivolume(x);

	reduce = x->batch_size;  // mean rather than a sum
	loss = 0;

	/*
	 * Compute the cross-entropy loss.  It is negative log-likelihood
	 * of the true class.  Loss is calculated over the entire mini-batch.
	 */
	for (unsigned item = 0; item < x->batch_size; item++) {
		const fpnum_t *xv = tensor_map_item(x, item);
		unsigned target_idx = UINT_MAX;

		// Get the target index (basically, argmax).
		for (unsigned i = 0; i < blen; i++) {
			if (targets[item * blen + i] > 0.99) {
				target_idx = i;
			}
		}
		if (__predict_false(target_idx == UINT_MAX)) {
			/*
			 * Not supposed to happen, but return NAN loss if
			 * the user feeds invalid targets.
			 */
			loss = NAN;
			break;
		}
		loss += -xv[target_idx] + layer->log_sum_exp[item];
	}
	loss /= reduce;

	/*
	 * Compute the combined gradient of softmax and cross-entropy loss.
	 */
	for (unsigned i = 0; i < len; i++) {
		grad_v[i] = (predictions[i] - targets[i]) / reduce;
	}

	// Indicate to softmax_backprop() that the loss is combined.
	layer->combined_loss = true;
	return loss;
}

static int
softmax_backprop(void *ctx, const layer_iter_t *,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *)
{
	softmax_layer_t *layer = ctx;
	const size_t len __unused = tensor_get_size(upstream_grad);

	/*
	 * softmax_compute_loss() provided the combined derivative.
	 * That is the only use case we support; otherwise, this would
	 * need to compute a Jacobian derivative of softmax.
	 *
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
softmax_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "softmax-loss",
		.flags = LI_SAVE_X_REF,
		.create = softmax_create,
		.destroy = softmax_destroy,
		.init = softmax_init,
		.forw_prop = softmax_forward,
		.back_prop = softmax_backprop,
		.compute_loss = softmax_compute_loss
	};
	layer_ops_register(&ops);
}
