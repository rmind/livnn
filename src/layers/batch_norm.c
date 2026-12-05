/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Batch normalization: a technique to initially adjust the input values
 * such that they would have zero mean/unit variance and then the learn
 * whether another distribution is better.
 *
 * This improves overall NN performance, although it appears that there
 * are competing theories explaining why that is the case.
 *
 * References:
 *
 *	Sergey Ioffe, Christian Szegedy, (2015),
 *	"Batch Normalization: Accelerating Deep Network Training by
 *	Reducing Internal Covariate Shift".
 *	https://arxiv.org/pdf/1502.03167.pdf
 *
 *	Shibani Santurkar, Dimitris Tsipras et al, (2018),
 *	"How Does Batch Normalization Help Optimization?".
 *	https://arxiv.org/abs/1805.11604
 *
 *	Yuxin Wu, Justin Johnson, (2021), "Rethinking 'Batch' in BatchNorm".
 *	https://arxiv.org/pdf/2105.07576
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "nn_impl.h"
#include "vpu_cpu_impl.h"
#include "tensor.h"
#include "layer.h"
#include "vector.h"
#include "utils.h"

#define	BN_EPSILON	(0.00001)	// provides numerical stability
#define	BN_DECAY	(0.1)

typedef struct {
	fpnum_t		decay;
	fpnum_t		epsilon;
	bool		force_stats_calc;

	// Buffers for mean and variance values.
	fpnum_t *	mean;
	fpnum_t *	variance;
	vpu_mem_t *	tmp_vars;

	nn_t *		nn;
	struct {
		/* Buffer for the input copy. */
		tensor_t *	x_buf;

		/* Variables saved for backpropagation. */
		tensor_t *	in;
		weights_t *	w;
	} backprop;
} bn_layer_t;

#define	W_PARAM_GAMMA	W_PARAM_0
#define	W_PARAM_BETA	W_PARAM_1

static int	batch_norm_init_backprop(void *, unsigned,
    const tensor_dims_t *in, tensor_dims_t *);

static void *
batch_norm_create(nn_t *nn, const layer_spec_t *spec)
{
	bn_layer_t *layer;

	if ((layer = calloc(1, sizeof(bn_layer_t))) == NULL) {
		return NULL;
	}
	layer->nn = nn;
	layer->epsilon = spec->epsilon ? spec->epsilon : BN_EPSILON;
	layer->decay = spec->decay ? spec->decay : BN_DECAY;
	layer->force_stats_calc = spec->force_stats_calc;
	return layer;
}

static void
batch_norm_destroy(void *ctx)
{
	bn_layer_t *layer = ctx;

	if (layer->tmp_vars) {
		vpu_mem_free(layer->tmp_vars);
	}
	if (layer->backprop.x_buf) {
		tensor_destroy(layer->backprop.x_buf);
	}
	free(layer->variance);
	free(layer->mean);
	free(layer);
}

static weights_spec_t
batch_norm_calc_params(const void *, const tensor_dims_t *in)
{
	const unsigned c = in->nchan;
	return (weights_spec_t){
		.sizes = {
			[W_PARAM_GAMMA] = c,
			[W_PARAM_BETA] = c,
			// Two moving averages (for mean and variance).
			[W_PARAM_AUX] = 2 * c,
		},
		.flags = {
			// Non-learnable; optimizer must not update.
			[W_PARAM_AUX] = WP_NO_UPDATE,
		},
	};
}

static int
batch_norm_init(void *ctx, unsigned batch_size,
    const tensor_dims_t *in, tensor_dims_t *out)
{
	bn_layer_t *layer = ctx;

	// Same dimensions
	*out = *in;

	layer->tmp_vars = vpu_mem_alloc(sizeof(float) * 2, VPU_RDWR);
	if (layer->tmp_vars == NULL) {
		goto err;
	}

	/*
	 * Allocate buffers for mean and variance values.
	 */
	layer->mean = calloc(in->nchan, sizeof(fpnum_t));
	if (layer->mean == NULL) {
		goto err;
	}
	layer->variance = calloc(in->nchan, sizeof(fpnum_t));
	if (layer->variance == NULL) {
		goto err;
	}

	// Forcing the stat calculations requires buffers used in backprop.
	if (layer->force_stats_calc && batch_norm_init_backprop(ctx,
	    batch_size, in, out) == -1) {
		goto err;
	}
	return 0;
err:
	// Note: let batch_norm_destroy() free any allocated memory.
	return -1;
}

static int
batch_norm_init_backprop(void *ctx, unsigned batch_size,
    const tensor_dims_t *in, tensor_dims_t *)
{
	bn_layer_t *layer = ctx;

	if (layer->backprop.x_buf) {
		// Nothing to do: already allocated from batch_norm_init().
		ASSERT(layer->force_stats_calc);
		return 0;
	}

	layer->backprop.x_buf = tensor_create(batch_size, in);
	if (layer->backprop.x_buf == NULL) {
		return -1;
	}
	return 0;
}

static inline fpnum_t *
get_mavg_mean(weights_t *w)
{
	return weights_map_values(w, W_PARAM_AUX);
}

static inline fpnum_t *
get_mavg_variance(weights_t *w)
{
	const weights_param_t p = weights_get(w, W_PARAM_AUX);
	fpnum_t *aux = weights_map_values(w, W_PARAM_AUX);
	return aux + (p.size / 2);
}

static void
batch_norm_init_params(const void *, weights_t *w)
{
	weights_param_t gamma = weights_get(w, W_PARAM_GAMMA);
	weights_param_t beta = weights_get(w, W_PARAM_BETA);
	weights_param_t mavg = weights_get(w, W_PARAM_AUX);
	const size_t n = mavg.size / 2;

	/*
	 * Initialize gamma (γ) to 1 and beta (β) to 0.
	 */
	vec_init(&gamma.values, 1, gamma.size);
	vec_init(&beta.values, 0, beta.size);

	/*
	 * Initialize mean to 0 and variance to 1.
	 */
	vec_init_range(&mavg.values, 0, 0, n);
	vec_init_range(&mavg.values, 1, n, n);
}

static inline fpnum_t *
mini_batch_mean(bn_layer_t *layer, tensor_t *in, weights_t *w)
{
	const tensor_dims_t *dims = &in->dims;
	const size_t clen = tensor_get_cvolume(in);
	const size_t n = in->batch_size * clen;
	vpu_addr_t tmp = vpu_mem_addr(layer->tmp_vars);
	vpu_addr_t vsum = vpu_mem_addr_at(&tmp, 1);
	fpnum_t *mavg_mean = get_mavg_mean(w);

	/*
	 * Mini-batch mean.
	 *
	 * See the comment in batch_norm_forward() on the logic.
	 */
	for (unsigned c = 0; c < dims->nchan; c++) {
		fpnum_t sum;

		/*
		 * Compute mean per "feature map" in each batch item ..
		 *
		 *	μⱼ = 1/n * ∑ xᵢⱼ
		 *
		 * Where ⱼ is the channel (c).
		 *
		 * Single feature map of W x H area is basically a
		 * channel in a single batch item.
		 */
		vec_init(&vsum, 0, 1);
		for (unsigned item = 0; item < in->batch_size; item++) {
			vpu_addr_t x = tensor_get_chan(in, item, c);
			vec_sum(&x, clen, &tmp);
			vec_xadd(&vsum, &tmp, 1);
		}
		vpu_mem_copyout(&vsum, &sum, sizeof(float));

		ASSERT(n > 0);
		layer->mean[c] = sum / n;

		/*
		 * Exponential moving average for mean.
		 */
		mavg_mean[c] = (layer->mean[c] * layer->decay) +
		    mavg_mean[c] * (1.0 - layer->decay);
	}
	return layer->mean;
}

static inline fpnum_t *
mini_batch_variance(bn_layer_t *layer, tensor_t *in,
    const fpnum_t * restrict mean, weights_t *w)
{
	tensor_t *x_buf = layer->backprop.x_buf;
	fpnum_t *var = layer->variance;
	fpnum_t *mavg_var = get_mavg_variance(w);
	const tensor_dims_t *dims = &in->dims;
	const size_t cvol = tensor_get_cvolume(in);
	const size_t n = in->batch_size * cvol;
	const size_t ma_n = MAX(n - 1, 1);
	vpu_addr_t tmp = vpu_mem_addr(layer->tmp_vars);
	vpu_addr_t vsum = vpu_mem_addr_at(&tmp, 1);

	ASSERT(n > 0);
	ASSERT(tensor_eq_dims(dims, &x_buf->dims));

	for (unsigned c = 0; c < dims->nchan; c++) {
		fpnum_t sqsum;

		/*
		 * Calculate per-channel variance:
		 *
		 *	σ²ⱼ = 1/n * ∑ (xᵢⱼ - μⱼ)²
		 */
		vec_init(&vsum, 0, 1);
		for (unsigned item = 0; item < in->batch_size; item++) {
			const vpu_addr_t x = tensor_get_chan(in, item, c);
			vpu_addr_t x_c = tensor_get_chan(x_buf, item, c);

			vec_copy(&x, &x_c, cvol);
			vec_xaddc(&x_c, cvol, -mean[c]);  // x -= μ
			vec_xpow(&x_c, cvol, 2);  // x²

			vec_sum(&x_c, cvol, &tmp);
			vec_xadd(&vsum, &tmp, 1);
		}
		vpu_mem_copyout(&vsum, &sqsum, sizeof(float));
		var[c] = sqsum / n;

		/*
		 * Exponential moving average for variance.
		 *
		 * Update the moving average; we are using unbiased
		 * variance here i.e. dividing by n - 1 rather than n.
		 * However, for an edge case where the entire volume
		 * is 1, then we use biased variance.
		 */
		mavg_var[c] = ((sqsum / ma_n) * layer->decay) +
		    mavg_var[c] * (1.0 - layer->decay);
	}
	return var;
}

__hot_func static int
batch_norm_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *w)
{
	bn_layer_t *layer = ctx;
	const tensor_dims_t *dims = &in->dims;
	const size_t cvol = tensor_get_cvolume(in);
	const fpnum_t *gamma = weights_map_values(w, W_PARAM_GAMMA);
	const fpnum_t *beta = weights_map_values(w, W_PARAM_BETA);
	fpnum_t * restrict var;
	fpnum_t * restrict mean;

	/*
	 * From Ioffe & Szegedy (2015), p. 5:
	 *
	 *	"In Alg. 1, we let B be the set of all values in a feature
	 *	map across both the elements of a mini-batch and spatial
	 *	locations – so for a mini-batch of size m and feature maps
	 *	of size p × q, we use the effective mini-batch of size
	 *	m' = |B| = m · p q."
	 *
	 * Formulas from Algorithm 1 in page 3.
	 *
	 * Note on terminology here:
	 * - "Feature map": a single input matrix of size H x W.
	 * - "Spatial location": a single point (x, y) within the input matrix.
	 *
	 * Therefore, the "effective mini-batch" is over a batch of input
	 * matrices, producing C (= channels / depth) means and variances.
	 */
	if (nn_backprop_enabled(layer->nn) || layer->force_stats_calc) {
		mean = mini_batch_mean(layer, in, w);
		var = mini_batch_variance(layer, in, mean, w);
		vpu_sync();
	} else {
		/* Use the learned mean/variance. */
		mean = get_mavg_mean(w);
		var = get_mavg_variance(w);
	}

	/*
	 * Batch normalization for a convolutional layer.
	 * They are computed over the B * W * H values.
	 */
	for (unsigned item = 0; item < in->batch_size; item++) {
		for (unsigned c = 0; c < dims->nchan; c++) {
			const vpu_addr_t x = tensor_get_chan(in, item, c);
			vpu_addr_t y = tensor_get_chan(out, item, c);
			const fpnum_t stddev = sqrtf(var[c] + layer->epsilon);

			/*
			 * Normalize and scale & shift:
			 *
			 *	x̂ = (xᵢ - μⱼ) / σ
			 *	yᵢ = γ * x̂ + β
			 *
			 * Per single feature map of W x H area.
			 */

			vec_copy(&x, &y, cvol);
			vec_xaddc(&y, cvol, -mean[c]);
			vec_xmultc(&y, cvol, 1.0 / stddev);  // x̂

			vec_xmultc(&y, cvol, gamma[c]);
			vec_xaddc(&y, cvol, beta[c]);
		}
		vpu_flush();
	}

	if (nn_backprop_enabled(layer->nn)) {
		/* Save the inputs for backpropagation. */
		layer->backprop.in = in;
		layer->backprop.w = w;
	}
	return 0;
}

static inline void
mini_batch_backprop(bn_layer_t *layer, const unsigned c,
    tensor_t *upstream_grad, tensor_t *downstream_grad_buf,
    vpu_addr_t *dgamma_c, vpu_addr_t *dbeta_c)
{
	tensor_t *x = layer->backprop.in, *x_norm_buf = downstream_grad_buf;
	const size_t cvol = tensor_get_cvolume(upstream_grad);
	fpnum_t inv_stddev = 1.0 / sqrtf(layer->variance[c] + layer->epsilon);
	const fpnum_t mean = layer->mean[c];
	vpu_addr_t tmp = vpu_mem_addr(layer->tmp_vars);

	/*
	 * We will (ab)use the downstream gradient tensor as a temporary
	 * buffer to compute x̂ and then the gradient.
	 */
	ASSERT(tensor_eq_dims(&x->dims, &x_norm_buf->dims));

	/*
	 * Calculating the derivatives of gamma and beta.
	 * Formulas from Ioffe & Szegedy (2015), p. 4.
	 *
	 * The dgamma and dbeta must have been already initialized to zero.
	 */
	for (unsigned item = 0; item < upstream_grad->batch_size; item++) {
		vpu_addr_t xc = tensor_get_chan(x, item, c);
		vpu_addr_t dl = tensor_get_chan(upstream_grad, item, c);
		vpu_addr_t x_norm = tensor_get_chan(x_norm_buf, item, c);

		/*
		 * Recompute x̂.
		 */
		vec_copy(&xc, &x_norm, cvol);
		vec_xaddc(&x_norm, cvol, -mean);
		vec_xmultc(&x_norm, cvol, inv_stddev);

		/*
		 *   ∂L      b   (      ∂L  )
		 *  ————  =  ∑   ( x̂_c ———— )
		 *  ∂γ_c    i=0  (     ∂O_c )
		 */
		vec_xmult(&x_norm, &dl, cvol);
		vec_sum(&x_norm, cvol, &tmp);
		vec_xadd(dgamma_c, &tmp, 1);

		/*
		 *   ∂L      b    ∂L
		 *  ————  =  ∑   ————
		 *  ∂β_c    i=0  ∂O_c
		 */
		vec_sum(&dl, cvol, &tmp);
		vec_xadd(dbeta_c, &tmp, 1);
	}
}

static int
batch_norm_backprop(void *ctx, const layer_iter_t *,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *grads)
{
	bn_layer_t *layer = ctx;
	tensor_t *x = layer->backprop.in;
	fpnum_t *gamma = weights_map_values(layer->backprop.w, W_PARAM_GAMMA);
	vpu_addr_t dgamma = weights_get_values(grads, W_PARAM_GAMMA);
	vpu_addr_t dbeta = weights_get_values(grads, W_PARAM_BETA);
	const unsigned nchan = upstream_grad->dims.nchan;
	const size_t cvol = tensor_get_cvolume(upstream_grad);
	const size_t batch_size = upstream_grad->batch_size;
	const size_t m = batch_size * cvol;

	/*
	 * Derivatives are defined in Ioffe & Szegedy (2015), page 4.
	 * In practice, we use a faster simplification.
	 */
	for (unsigned chan = 0; chan < nchan; chan++) {
		vpu_addr_t vdgamma_c = vpu_mem_addr_at(&dgamma, chan);
		vpu_addr_t vdbeta_c = vpu_mem_addr_at(&dbeta, chan);
		fpnum_t dgamma_c, dbeta_c;

		/*
		 * Calculating ∂L/∂γ and ∂L/∂β.
		 */
		mini_batch_backprop(layer, chan, upstream_grad,
		    downstream_grad, &vdgamma_c, &vdbeta_c);
		vpu_mem_copyout(&vdgamma_c, &dgamma_c, sizeof(float));
		vpu_mem_copyout(&vdbeta_c, &dbeta_c, sizeof(float));
		vpu_sync();

		/*
		 * Calculating ∂L/∂X.
		 *
		 * Reference formula provided Santurkar et al (2018),
		 * Appendix C.1, Fact C.1 (page 19).  The following formula
		 * is converted to the notation used in this code and with
		 * the relevant expressions in the last two terms substituted
		 * with ∂L/∂γ and ∂L/∂β to illustrate how these derivatives
		 * get reused to simplify the calculation.
		 *
		 *   ∂L      γ   (   ( ∂L )      ∂L           ∂L  )
		 *   ——  =  ———  ( m ( —— )  -  ————  -  x̂_c ———— )
		 *   ∂X     m σ  (   ( ∂O )     ∂β_c         ∂γ_c )
		 *
		 * Using the local variables for the notation (and with σ
		 * substituted for inverse std. dev.):
		 *
		 *   x_norm = (x - mean) * inv_stddev
		 *   dx = (gamma * inv_stddev / m) *
		 *        (m * dl - dbeta - x_norm * dgamma)
		 */
		const fpnum_t var = layer->variance[chan];
		const fpnum_t inv_stddev = 1.0 / sqrtf(var + layer->epsilon);
		const fpnum_t a = gamma[chan] * inv_stddev;
		const fpnum_t a1m = a / m;
		const fpnum_t b = a1m * inv_stddev * dgamma_c;
		const fpnum_t c = a1m * dbeta_c - b * layer->mean[chan];

		/*
		 * With the introduced scalars, dx can now be computed as:
		 *
		 *   dx = a * dl - a1m * dbeta − b(x - mean)
		 *      = a * dl - a1m * dbeta − b * x + b * mean
		 *      = a * dl - b * x - (a1m * dbeta - b * mean)
		 *      = a * dl - b * x - c
		 */
		for (unsigned item = 0; item < batch_size; item++) {
			const vpu_addr_t xc = tensor_get_chan(x, item, chan);
			const vpu_addr_t dl = tensor_get_chan(
			    upstream_grad, item, chan);
			vpu_addr_t dx = tensor_get_chan(
			    downstream_grad, item, chan);

			vec_copy(&dl, &dx, cvol);
			vec_xmultc(&dx, cvol, a);
			vec_xmult_addc(&dx, &xc, cvol, -b);
			vec_xaddc(&dx, cvol, -c);
		}
		vpu_flush();
	}
	return 0;
}

static void __constructor
batch_norm_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "batch-norm",
		.create = batch_norm_create,
		.destroy = batch_norm_destroy,
		.init = batch_norm_init,
		.init_back_prop = batch_norm_init_backprop,
		.calc_params = batch_norm_calc_params,
		.init_params = batch_norm_init_params,
		.forw_prop = batch_norm_forward,
		.back_prop = batch_norm_backprop,
	};
	layer_ops_register(&ops);
}
