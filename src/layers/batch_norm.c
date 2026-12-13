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

	/*
	 * Host buffer for ∂L/∂γ and ∂L/∂β, copied out from the gradients
	 * in one operation.  Size: 2 * C values.
	 */
	fpnum_t *	dgrads;

	/*
	 * VPU scratch: [0] holds a temporary partial sum, followed by
	 * C per-channel accumulators.  Accumulating all channels on the
	 * VPU allows to use a single copyout.
	 */
	vpu_mem_t *	tmp_vars;

	nn_t *		nn;
} bn_layer_t;

#define	W_PARAM_GAMMA	W_PARAM_0
#define	W_PARAM_BETA	W_PARAM_1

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
	free(layer->dgrads);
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
batch_norm_init(void *ctx, unsigned,
    const tensor_dims_t *in, tensor_dims_t *out)
{
	bn_layer_t *layer = ctx;

	// Same dimensions
	*out = *in;

	layer->tmp_vars = vpu_mem_alloc(sizeof(float) * (1 + in->nchan),
	    VPU_RDWR);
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
	layer->dgrads = calloc(2 * in->nchan, sizeof(fpnum_t));
	if (layer->dgrads == NULL) {
		goto err;
	}
	return 0;
err:
	// Note: let batch_norm_destroy() free any allocated memory.
	return -1;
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
	const unsigned nchan = in->dims.nchan;
	const size_t clen = tensor_get_cvolume(in);
	const size_t n = in->batch_size * clen;
	vpu_addr_t tmp = vpu_mem_addr(layer->tmp_vars);
	vpu_addr_t vsums = vpu_mem_addr_at(&tmp, 1);
	fpnum_t *mavg_mean = get_mavg_mean(w);
	fpnum_t *mean = layer->mean;

	/*
	 * Mini-batch mean.
	 *
	 * See the comment in batch_norm_forward() on the logic.
	 *
	 * Compute mean per "feature map" in each batch item ..
	 *
	 *	μⱼ = 1/n * ∑ xᵢⱼ
	 *
	 * Where ⱼ is the channel (c).
	 *
	 * Single feature map of W x H area is basically a channel in
	 * a single batch item.  First, enqueue the sums for all channels,
	 * accumulating them on the VPU; then copy them out in one go.
	 */
	vec_init(&vsums, 0, nchan);
	for (unsigned c = 0; c < nchan; c++) {
		vpu_addr_t vsum_c = vpu_mem_addr_at(&vsums, c);

		for (unsigned item = 0; item < in->batch_size; item++) {
			vpu_addr_t x = tensor_get_chan(in, item, c);
			vec_sum(&x, clen, &tmp);
			vec_xadd(&vsum_c, &tmp, 1);
		}
	}
	if (vpu_mem_copyout(&vsums, mean, nchan * sizeof(fpnum_t)) != 0) {
		return NULL;
	}

	ASSERT(n > 0);
	for (unsigned c = 0; c < nchan; c++) {
		mean[c] /= n;

		/*
		 * Exponential moving average for mean.
		 */
		mavg_mean[c] = (mean[c] * layer->decay) +
		    mavg_mean[c] * (1.0 - layer->decay);
	}
	return mean;
}

static inline fpnum_t *
mini_batch_variance(bn_layer_t *layer, tensor_t *in, tensor_t *out,
    const fpnum_t * restrict mean, weights_t *w)
{
	const tensor_dims_t *dims = &in->dims;
	const unsigned nchan = dims->nchan;
	const size_t cvol = tensor_get_cvolume(in);
	const size_t n = in->batch_size * cvol;
	const size_t ma_n = MAX(n - 1, 1);
	vpu_addr_t tmp = vpu_mem_addr(layer->tmp_vars);
	vpu_addr_t vsums = vpu_mem_addr_at(&tmp, 1);
	fpnum_t *mavg_var = get_mavg_variance(w);
	fpnum_t *var = layer->variance;

	ASSERT(n > 0);
	ASSERT(tensor_eq_dims(dims, &out->dims));

	/*
	 * Calculate per-channel variance:
	 *
	 *	σ²ⱼ = 1/n * ∑ (xᵢⱼ - μⱼ)²
	 *
	 * As with the mean, enqueue the sums of squares for all channels
	 * and then copy them out in one go.
	 *
	 * Note: we (ab)use the output tensor as a temporary buffer.
	 */
	vec_init(&vsums, 0, nchan);
	for (unsigned c = 0; c < nchan; c++) {
		vpu_addr_t vsum_c = vpu_mem_addr_at(&vsums, c);

		for (unsigned item = 0; item < in->batch_size; item++) {
			const vpu_addr_t x = tensor_get_chan(in, item, c);
			vpu_addr_t x_c = tensor_get_chan(out, item, c);

			vec_copy(&x, &x_c, cvol);
			vec_xaddc(&x_c, cvol, -mean[c]);  // x -= μ
			vec_xpow(&x_c, cvol, 2);  // x²

			vec_sum(&x_c, cvol, &tmp);
			vec_xadd(&vsum_c, &tmp, 1);
		}
	}
	if (vpu_mem_copyout(&vsums, var, nchan * sizeof(fpnum_t)) != 0) {
		return NULL;
	}

	for (unsigned c = 0; c < nchan; c++) {
		const fpnum_t sqsum = var[c];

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
		if (mean == NULL) {
			return -1;
		}
		var = mini_batch_variance(layer, in, out, mean, w);
		if (var == NULL) {
			return -1;
		}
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
			const fpnum_t inv_stddev =
			    1.0 / sqrtf(var[c] + layer->epsilon);
			const fpnum_t scale = gamma[c] * inv_stddev;
			const fpnum_t shift = beta[c] - mean[c] * scale;

			/*
			 * Normalize and scale & shift:
			 *
			 *	x̂ = (xᵢ - μⱼ) / σ
			 *	yᵢ = γ * x̂ + β
			 *
			 * Per single feature map of W x H area.  Folding
			 * the constants, such that:
			 *
			 *	yᵢ = xᵢ * (γ / σ) + (β - μⱼ * γ / σ)
			 *	   = xᵢ * scale + shift
			 */
			vec_copy(&x, &y, cvol);
			vec_xmultc(&y, cvol, scale);
			vec_xaddc(&y, cvol, shift);
		}
		vpu_flush();
	}
	return 0;
}

static inline void
mini_batch_backprop(bn_layer_t *layer, const unsigned c, tensor_t *x,
    tensor_t *upstream_grad, tensor_t *downstream_grad_buf,
    vpu_addr_t *dgamma_c, vpu_addr_t *dbeta_c)
{
	tensor_t *x_norm_buf = downstream_grad_buf;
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
batch_norm_backprop(void *ctx, const layer_iter_t *iter,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *grads)
{
	bn_layer_t *layer = ctx;
	layer_t *l = layer_iter_getlayer(iter);
	weights_t *w = layer_get_w(l);
	fpnum_t *gamma = weights_map_values(w, W_PARAM_GAMMA);
	vpu_addr_t dgamma = weights_get_values(grads, W_PARAM_GAMMA);
	vpu_addr_t dbeta = weights_get_values(grads, W_PARAM_BETA);
	const unsigned nchan = upstream_grad->dims.nchan;
	const size_t cvol = tensor_get_cvolume(upstream_grad);
	const size_t batch_size = upstream_grad->batch_size;
	const size_t m = batch_size * cvol;
	tensor_t *x;

	if ((x = layer_get_x(l)) == NULL) {
		return -1;
	}

	/*
	 * Derivatives are defined in Ioffe & Szegedy (2015), page 4.
	 * In practice, we use a faster simplification.
	 *
	 * Phase 1: enqueue the calculation of ∂L/∂γ and ∂L/∂β for all
	 * channels.  Each channel uses its own region of the downstream
	 * gradient as a scratch buffer, so the channels do not interfere.
	 */
	for (unsigned chan = 0; chan < nchan; chan++) {
		vpu_addr_t vdgamma_c = vpu_mem_addr_at(&dgamma, chan);
		vpu_addr_t vdbeta_c = vpu_mem_addr_at(&dbeta, chan);

		mini_batch_backprop(layer, chan, x, upstream_grad,
		    downstream_grad, &vdgamma_c, &vdbeta_c);
	}

	/*
	 * Copy out ∂L/∂γ and ∂L/∂β of all channels with a single
	 * operation (and a single wait).  These are the two leading
	 * parameters, therefore copy out just the first 2 * C values:
	 * [γ₀ .. γ_C-1, β₀ .. β_C-1].
	 */
	ASSERT(weights_get(grads, W_PARAM_GAMMA).size == nchan);
	ASSERT(weights_get(grads, W_PARAM_BETA).size == nchan);

	if (weights_copyout(grads, layer->dgrads, 2 * nchan) == -1) {
		return -1;
	}

	/*
	 * Phase 2: calculate ∂L/∂X for each channel, which overwrites
	 * the scratch values in the downstream gradient.
	 */
	for (unsigned chan = 0; chan < nchan; chan++) {
		const fpnum_t dgamma_c = layer->dgrads[chan];
		const fpnum_t dbeta_c = layer->dgrads[nchan + chan];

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
		.flags = LI_SAVE_X_REF,
		.create = batch_norm_create,
		.destroy = batch_norm_destroy,
		.init = batch_norm_init,
		.calc_params = batch_norm_calc_params,
		.init_params = batch_norm_init_params,
		.forw_prop = batch_norm_forward,
		.back_prop = batch_norm_backprop,
	};
	layer_ops_register(&ops);
}
