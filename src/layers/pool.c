/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Pooling layer.
 *
 * Pooling is a non-linear down-sampling operation.  It reduces the
 * spatial size of the representation, thus reducing the amount of
 * parameters and computation in the network.
 *
 * Reference:
 *
 *	Kunihiko Fukushima, (1980), "Neocognitron: A self-organizing neural
 *	network model for a mechanism of pattern recognition unaffected by
 *	shift in position". Biological Cybernetics, vol. 6, p. 193-202.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>

#define	_POOL_IMPL_PRIVATE
#include "nn_impl.h"
#include "tensor.h"
#include "layer.h"
#include "layerops.h"
#include "mathsubr.h"
#include "vpu_impl.h"
#include "vpu_cpu_impl.h"
#include "utils.h"

typedef fpnum_t (*pool_func_t)(const fpnum_t, const fpnum_t);

static void *
pool_create(nn_t *nn, const layer_spec_t *spec)
{
	const unsigned padding =
	    (spec->padding == LAYER_PAD_HALFKSIZE) ?
	    (spec->kernel_size / 2) : (unsigned)spec->padding;
	pool_layer_t *layer;

	// Each window must contain at least one input element.
	if (padding >= spec->kernel_size) {
		nn_decl_errx(nn, NN_ERR_INVALID, "pooling padding (%d) must be "
		    "smaller than the kernel size (%u)", spec->padding,
		    spec->kernel_size);
		return NULL;
	}

	if ((layer = calloc(1, sizeof(pool_layer_t))) == NULL) {
		return NULL;
	}

	layer->kernel_size = spec->kernel_size;
	layer->padding = padding;
	layer->stride = MAX(spec->stride, 1);

	return layer;
}

static int
pool_init(void *ctx, unsigned, const tensor_dims_t *in, tensor_dims_t *out)
{
	const pool_layer_t *layer = ctx;

	/*
	 * Same as with a convolutional layer.
	 */
	out->width = calc_spatial_dim(in->width, layer->kernel_size,
	    layer->padding, layer->stride, 1 /* dilation */);
	out->height = calc_spatial_dim(in->height, layer->kernel_size,
	    layer->padding, layer->stride, 1 /* dilation */);
	out->nchan = in->nchan;
	return 0;
}

/*
 * Helper operations for maxpool and avgpool.  NOTE: we ask the compiler
 * to clone functions with __always_inline as well as use constant propagation
 * for the parameters.  Therefore, the compiler will generate the optimized
 * maxpool_forward() and avgpool_forward() in the end.
 */

__always_inline static inline fpnum_t
pool_max(const fpnum_t a, const fpnum_t b)
{
	return MAX(a, b);
}

__always_inline static inline fpnum_t
pool_sum(const fpnum_t a, const fpnum_t b)
{
	return a + b;
}

/*
 * pool_2d: a generic pooling operation which takes an arbitrary
 * function and runs it on each spatial block.
 */
__always_inline static inline void
pool_2d(const pool_layer_t *layer, const fpnum_t acc_init_val,
    const unsigned div, pool_func_t acc_op, const fpnum_t * restrict v,
    const tensor_dims_t *in, tensor_dims_t *out, fpnum_t * restrict v_out)
{
	// Load into const vars: hint for the compiler and helps readability.
	const unsigned s = layer->stride;
	const unsigned p = layer->padding;
	const unsigned ksize = layer->kernel_size;
	const unsigned h_in = in->height;
	const unsigned w_in = in->width;
	const unsigned h_out = out->height;
	const unsigned w_out = out->width;

	/*
	 * Iterate through the *output* matrix dimensions (H_out x W_out).
	 */

	for (unsigned y = 0; y < h_out; y++) {
		for (unsigned x = 0; x < w_out; x++) {
			fpnum_t a = acc_init_val;  // initial accumulator value
			unsigned v_off;

			/*
			 * Iterate through the receptive field (K x K).
			 */
			for (unsigned ky = 0; ky < ksize; ky++) {
				const unsigned y_in = (y * s) + ky - p;

				/*
				 * May happen with non-zero padding: we let
				 * the [x_in, y_in] go out bounds (overflow
				 * if negative).  These checks are to ignore
				 * the imaginary padding elements outside the
				 * input matrix boundaries.
				 */
				if (y_in >= h_in) {
					continue;
				}

				for (unsigned kx = 0; kx < ksize; kx++) {
					const unsigned x_in = (x * s) + kx - p;
					unsigned off;

					if (x_in >= w_in) {
						continue;
					}

					/*
					 * Compute the offset of the input
					 * element, given the coordinates.
					 *
					 * Apply the accumulator function.
					 */
					off = (y_in * w_in) + x_in;
					a = acc_op(a, v[off]);
				}
			}

			/*
			 * Compute the offset of the output element and
			 * populate the output matrix element.
			 */
			v_off = y * w_out + x;
			v_out[v_off] = a / div;
		}
	}
}

__always_inline static inline void
pool_forward(const pool_layer_t *layer, const fpnum_t acc_init_val,
    const unsigned div, pool_func_t acc_op, tensor_t *in, tensor_t *out)
{
	const unsigned nplanes = in->batch_size * in->dims.nchan;
	const size_t in_psize = in->dims.height * in->dims.width;
	const size_t out_psize = out->dims.height * out->dims.width;
	const vpu_addr_t vin = tensor_get_vals(in);
	const vpu_addr_t vout = tensor_get_vals(out);
	const fpnum_t *x = vpu_addr_to_ptr(&vin);
	fpnum_t *v_out = vpu_addr_to_ptr(&vout);

	/*
	 * Each channel of each batch item is a separate 2D plane.
	 */
	for (unsigned i = 0; i < nplanes; i++) {
		pool_2d(layer, acc_init_val, div, acc_op,
		    x + (i * in_psize), &in->dims, &out->dims,
		    v_out + (i * out_psize));
	}
}

__hot_func static void
cpu_maxpool_forward(const pool_layer_t *layer, tensor_t *in, tensor_t *out)
{
	pool_forward(layer, FPNUM_MIN, 1, pool_max, in, out);
}

__hot_func static void
cpu_avgpool_forward(const pool_layer_t *layer, tensor_t *in, tensor_t *out)
{
	const unsigned ks = layer->kernel_size * layer->kernel_size;

	pool_forward(layer, 0, ks, pool_sum, in, out);
}

/*
 * maxpool_backprop: backpropagation of the maxpool layer.
 *
 * The logic is based on the derivative on the max() function: the input
 * element which was used in the forward-feed, i.e. the position with the
 * greatest value, gets the upstream value when computing the downstream
 * gradient for that position (remember, it has the same shape as input).
 *
 * Note that we accumulate, as we slide the window i.e. multiple windows
 * might contribute to the same element.
 */

static inline void
maxpool_backprop_c(const pool_layer_t *layer, const tensor_dims_t *in,
    const tensor_dims_t *out, const fpnum_t * restrict dl,
    const fpnum_t * restrict in_x, fpnum_t * restrict dx)
{
	// Load into const vars: hint for the compiler and helps readability.
	const unsigned s = layer->stride;
	const unsigned p = layer->padding;
	const unsigned ksize = layer->kernel_size;
	const unsigned h_in = in->height;
	const unsigned w_in = in->width;
	const unsigned h_out = out->height;
	const unsigned w_out = out->width;

	for (unsigned y = 0; y < h_out; y++) {
		for (unsigned x = 0; x < w_out; x++) {
			// Compute the offset of the ∂L/∂O element.
			const unsigned v_off = y * w_out + x;
			fpnum_t mval = FPNUM_MIN;
			unsigned taken_idx = UINT_MAX;

			/*
			 * Iterate through the receptive field (K x K).
			 */
			for (unsigned ky = 0; ky < ksize; ky++) {
				const unsigned y_in = (y * s) + ky - p;

				if (y_in >= h_in) {
					continue;
				}

				for (unsigned kx = 0; kx < ksize; kx++) {
					const unsigned x_in = (x * s) + kx - p;
					unsigned off;

					if (x_in >= w_in) {
						continue;
					}

					off = (y_in * w_in) + x_in;
					if (in_x[off] > mval) {
						taken_idx = off;
						mval = in_x[off];
					}
				}
			}

			// Take the upstream value if this element was the max.
			if (taken_idx != UINT_MAX) {
				dx[taken_idx] += dl[v_off];
			}
		}
	}
}

static int
maxpool_backprop(void *ctx, const layer_iter_t *iter, tensor_t *upstream_grad,
    tensor_t *downstream_grad, weights_t *)
{
	const pool_ops_t *ops = vpu_get_ops(V_POOL_OPS);
	tensor_t *x;

	if ((x = layer_get_x(layer_iter_getlayer(iter))) == NULL) {
		return -1;
	}
	ops->maxpool_backward(ctx, x, upstream_grad, downstream_grad);
	return 0;
}

/*
 * avgpool_backprop: backpropagation of the avgpool layer.
 *
 * The logic is based on the derivative of average; definition:
 *
 *         x_1+x_2+..+x_n     dy     1
 *   y  =  ——————————————  ;  ——  =  —
 *               n            dx     n
 *
 * In other words, we take the upstream gradient values and divide them by
 * the kernel volume.  Note that we accumulate, as we slide the window.
 */

static inline void
avgpool_backprop_c(const pool_layer_t *layer, const tensor_dims_t *in,
    const tensor_dims_t *out, const fpnum_t * restrict dl,
    fpnum_t * restrict dx)
{
	// Load into const vars: hint for the compiler and helps readability.
	const unsigned s = layer->stride;
	const unsigned p = layer->padding;
	const unsigned ksize = layer->kernel_size;
	const unsigned kvol = ksize * ksize;
	const unsigned h_in = in->height;
	const unsigned w_in = in->width;
	const unsigned h_out = out->height;
	const unsigned w_out = out->width;

	for (unsigned y = 0; y < h_out; y++) {
		for (unsigned x = 0; x < w_out; x++) {
			// Compute the offset of the ∂L/∂O element.
			const unsigned v_off = y * w_out + x;

			/*
			 * Iterate through the receptive field (K x K).
			 */
			for (unsigned ky = 0; ky < ksize; ky++) {
				const unsigned y_in = (y * s) + ky - p;

				if (y_in >= h_in) {
					continue;
				}

				// Distribute across all inputs in the window.
				for (unsigned kx = 0; kx < ksize; kx++) {
					const unsigned x_in = (x * s) + kx - p;
					unsigned off;

					if (x_in >= w_in) {
						continue;
					}

					off = (y_in * w_in) + x_in;
					dx[off] += dl[v_off] / kvol;
				}
			}
		}
	}
}

static int
avgpool_backprop(void *ctx, const layer_iter_t *, tensor_t *upstream_grad,
    tensor_t *downstream_grad, weights_t *)
{
	const pool_ops_t *ops = vpu_get_ops(V_POOL_OPS);
	ops->avgpool_backward(ctx, upstream_grad, downstream_grad);
	return 0;
}

static void
cpu_maxpool_backward(const pool_layer_t *layer, tensor_t *x,
    tensor_t *upstream_grad, tensor_t *downstream_grad)
{
	const tensor_dims_t *idims = &downstream_grad->dims;
	const tensor_dims_t *odims = &upstream_grad->dims;
	const unsigned nplanes = downstream_grad->batch_size * idims->nchan;
	const size_t in_psize = idims->height * idims->width;
	const size_t out_psize = odims->height * odims->width;
	const vpu_addr_t vx = tensor_get_vals(x);
	const vpu_addr_t vdl = tensor_get_vals(upstream_grad);
	const vpu_addr_t vdx = tensor_get_vals(downstream_grad);
	const fpnum_t *in_x = vpu_addr_to_ptr(&vx);
	const fpnum_t *dl = vpu_addr_to_ptr(&vdl);
	fpnum_t *dx = vpu_addr_to_ptr(&vdx);

	ASSERT(tensor_eq_dims(&x->dims, idims));
	memset(dx, 0, tensor_get_nbytes(downstream_grad));

	for (unsigned i = 0; i < nplanes; i++) {
		maxpool_backprop_c(layer, idims, odims, dl + (i * out_psize),
		    in_x + (i * in_psize), dx + (i * in_psize));
	}
}

static void
cpu_avgpool_backward(const pool_layer_t *layer,
    tensor_t *upstream_grad, tensor_t *downstream_grad)
{
	const tensor_dims_t *idims = &downstream_grad->dims;
	const tensor_dims_t *odims = &upstream_grad->dims;
	const unsigned nplanes = downstream_grad->batch_size * idims->nchan;
	const size_t in_psize = idims->height * idims->width;
	const size_t out_psize = odims->height * odims->width;
	const vpu_addr_t vdl = tensor_get_vals(upstream_grad);
	const vpu_addr_t vdx = tensor_get_vals(downstream_grad);
	const fpnum_t *dl = vpu_addr_to_ptr(&vdl);
	fpnum_t *dx = vpu_addr_to_ptr(&vdx);

	memset(dx, 0, tensor_get_nbytes(downstream_grad));

	for (unsigned i = 0; i < nplanes; i++) {
		avgpool_backprop_c(layer, idims, odims,
		    dl + (i * out_psize), dx + (i * in_psize));
	}
}

static void
pool_symbolic_descr(const void *ctx, FILE *fp)
{
	const pool_layer_t *layer = ctx;
	const unsigned ks = layer->kernel_size;

	fprintf(fp, "%ux%u", ks, ks);
	if (layer->padding)
		fprintf(fp, "-p%u", layer->padding);
	fprintf(fp, "-s%u", layer->stride);
}

/*
 * Provide two layers: maxpool and avgpool.
 */

static int
maxpool_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *)
{
	const pool_ops_t *ops = vpu_get_ops(V_POOL_OPS);
	ops->maxpool_forward(ctx, in, out);
	return 0;
}

static int
avgpool_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *)
{
	const pool_ops_t *ops = vpu_get_ops(V_POOL_OPS);
	ops->avgpool_forward(ctx, in, out);
	return 0;
}

static void __constructor_p(1000)
pool_cpu_ops_register(void)
{
	static const pool_ops_t pool_cpu_ops = {
		.maxpool_forward	= cpu_maxpool_forward,
		.maxpool_backward	= cpu_maxpool_backward,
		.avgpool_forward	= cpu_avgpool_forward,
		.avgpool_backward	= cpu_avgpool_backward,
	};
	vpu_register_ops(VPU_CPU, V_POOL_OPS, &pool_cpu_ops, NULL);
}

static void __constructor
maxpool_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "max-pool",
		.flags = LI_SAVE_X_REF,
		.create = pool_create,
		.init = pool_init,
		.calc_params = NULL,  // no learnable parameters
		.forw_prop = maxpool_forward,
		.back_prop = maxpool_backprop,
		.get_symbolic_descr = pool_symbolic_descr,
	};
	layer_ops_register(&ops);
}

static void __constructor
avgpool_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "avg-pool",
		.flags = LI_SAVE_X_REF,
		.create = pool_create,
		.init = pool_init,
		.calc_params = NULL,  // no learnable parameters
		.forw_prop = avgpool_forward,
		.back_prop = avgpool_backprop,
		.get_symbolic_descr = pool_symbolic_descr,
	};
	layer_ops_register(&ops);
}
