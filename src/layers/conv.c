/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Convolutional layer
 *
 * A quick recap: the convolution operation is a central operation during
 * which the features are detected.  A convolution is a mathematical
 * operation on two functions which produces a third function; in CNNs,
 * the two functions are inputs and learnable filters; ultimately, the
 * network learns how to produce optimal functions for the purpose of
 * detecting the desirable patterns.
 *
 * A key difference between the linear (fully-connected) and convolutional
 * layer is that the weight is used once per neuron in the former, while in
 * the latter the weights are shared within the layer.
 *
 * Terminology varies and may be inconsistent in literature:
 *
 * - Input feature map - a multi-dimensional input tensor; initially, it
 *   is an image, typically with three RGB channels, represented as three
 *   input matrices, therefore for the sake of simplification, the layer
 *   input is sometimes just called an "image".
 *
 * - Output feature map - output of the layer, a multi-dimensional tensor.
 *
 * - Kernel - a convolution matrix; may be used in the context of how
 *   the kernel is applied during the convolution operation (size, stride,
 *   padding), but is often used interchangeably with "filter" / "weights".
 *
 * - Filters or weights - a set of convolution matrices (kernels) and may
 *   be used in the context of multi-dimensionality and back-propagation.
 *
 * - Receptive field / patch / window - a spatial block, an area of the
 *   input matrix, where the kernel is applied as a sliding window.
 *
 * Note: convolution and cross-correlation are mathematically different
 * operations.  Convolution operation can be defined as cross-correlation
 * with the kernel rotated by 180 degrees.
 *
 * References:
 *
 *	Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner, (1998),
 *	"Gradient-based learning applied to document recognition",
 *	Proceedings of the IEEE 86(11), p. 2278-2324.
 *	http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf
 *
 *	Kumar Chellapilla, Sidd Puri, Patrice Simard, (2006),
 *	"High performance convolutional neural networks for document
 *	processing". In Tenth International Workshop on Frontiers in
 *	Handwriting Recognition.
 *	https://inria.hal.science/inria-00112631/document
 *
 *	Vincent Dumoulin, Francesco Visin, (2018), "A guide to convolution
 *	arithmetic for deep learning".
 *	https://arxiv.org/pdf/1603.07285.pdf
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "nn_impl.h"
#include "matrix.h"
#include "vector.h"
#include "tensor.h"
#include "layer.h"
#include "layerops.h"
#include "utils.h"

typedef struct {
	nn_t *		nn;

	/* Hyper-parameters concerning this layer. */
	unsigned	kernel_size;
	unsigned	filters;
	unsigned	stride;
	unsigned	padding;
	unsigned	dilation;

	/* Tensor to store the input after the im2col() operation. */
	tensor_t *	cols;

	struct {
		/* im2col/col2im backprop buffers. */
		tensor_t *		x_cols;
		tensor_t *		dx_cols;

		/* Variables saved for the backprop. */
		tensor_t *		in;
		weights_t *		w;
	} backprop;
} conv_layer_t;

static void *
conv_create(nn_t *nn, const layer_spec_t *spec)
{
	conv_layer_t *layer;

	if (!spec->kernel_size) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "invalid or missing filter (kernel) size", NULL);
		return NULL;
	}
	if (!spec->filters) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "invalid number of filters", NULL);
		return NULL;
	}

	if ((layer = calloc(1, sizeof(conv_layer_t))) == NULL) {
		return NULL;
	}
	layer->nn = nn;

	/*
	 * Obtain hyperparameters.
	 */
	layer->kernel_size = spec->kernel_size;
	layer->filters = spec->filters;
	layer->padding =
	    (spec->padding == LAYER_PAD_HALFKSIZE) ?
	    (spec->kernel_size / 2) : (unsigned)spec->padding;
	layer->stride = MAX(spec->stride, 1);
	layer->dilation = 1;  // TODO

	return layer;
}

static void
conv_destroy(void *ctx)
{
	conv_layer_t *layer = ctx;
	tensor_t *t[] = {
		layer->cols,
		layer->backprop.x_cols,
		layer->backprop.dx_cols,
	};

	for (unsigned i = 0; i < __arraycount(t); i++) {
		if (t[i]) {
			tensor_destroy(t[i]);
		}
	}
	free(layer);
}

static weights_spec_t
conv_calc_params(const void *ctx, const tensor_dims_t *in)
{
	const conv_layer_t *layer = ctx;
	const unsigned kvol = layer->kernel_size * layer->kernel_size;

	/*
	 * Definitions:
	 *
	 *	n x m - filter size (kernel volume)
	 *	l - input feature maps i.e. the number of channels
	 *	k - output feature maps i.e. number of filters
	 *	1 - bias values
	 *
	 * Total number of parameters: (n * m * l + 1) * k
	 *
	 * We separate the kernels and bias parameters, though.
	 */
	return (weights_spec_t){
		.sizes = {
			[W_PARAM_WEIGHTS] = kvol * in->nchan * layer->filters,
			[W_PARAM_BIAS] = layer->filters,
		},
	};
}

/*
 * conv_init: given the input tensor dimensions, compute the output
 * dimensions and initialize any buffers.
 */
static int
conv_init(void *ctx, unsigned batch_size, const tensor_dims_t *in,
    tensor_dims_t *out)
{
	conv_layer_t *layer = ctx;
	const unsigned ksize = layer->kernel_size;

	/*
	 * Output dimensions.
	 */
	out->width = calc_spatial_dim(in->width, layer->kernel_size,
	    layer->padding, layer->stride, layer->dilation);
	out->height = calc_spatial_dim(in->height, layer->kernel_size,
	    layer->padding, layer->stride, layer->dilation);
	/* The number of filters is the number of output channels. */
	out->nchan = layer->filters;

	/*
	 * A buffer to store the im2col() operation output.
	 *
	 * im2col operation produces a matrix of (C x K^2) rows and
	 * (H_out x W_out) columns.  The channels are just stacked
	 * together.  The output tensor preserves the batch size.
	 */
	const tensor_dims_t col_dims = {
		.nchan = in->nchan,
		.height = ksize * ksize,
		.width = out->width * out->height,
	};
	layer->cols = tensor_create(batch_size, &col_dims);
	if (layer->cols == NULL) {
		return -1;
	}
	return 0;
}

/*
 * conv_init_backprop: allocate tensors/memory for the backpropagation
 * buffers and local gradients.
 *
 * NOTE: Upstream gradient ∂L/∂O has the same shape as the layer's output.
 */
static int
conv_init_backprop(void *ctx, unsigned batch_size, const tensor_dims_t *in,
    tensor_dims_t *out)
{
	conv_layer_t *layer = ctx;
	const unsigned ksize = layer->kernel_size;
	const tensor_dims_t x_col_dims = {
		.nchan = in->nchan,
		.height = ksize * ksize,
		.width = out->width * out->height,
	};
	const tensor_dims_t dx_col_dims = {
		.nchan = in->nchan,
		.height = ksize * ksize,
		.width = out->width * out->height,
	};

	/*
	 * Allocate a buffer for im2col(X), to be convolved with ∂L/∂O.
	 */
	layer->backprop.x_cols = tensor_create(batch_size, &x_col_dims);
	if (layer->backprop.x_cols == NULL) {
		goto err;
	}

	/*
	 * Allocate a buffer for ∂L/∂X before col2im().
	 */
	layer->backprop.dx_cols = tensor_create(batch_size, &dx_col_dims);
	if (layer->backprop.dx_cols == NULL) {
		goto err;
	}
	return 0;
err:
	// Note: let conv_destroy() free any allocate memory.
	return -1;
}

static inline void
conv_add_bias(tensor_t *t, const unsigned item,
    vpu_addr_t *bias, unsigned bias_count)
{
	void *bias_base = vpu_mem_map(bias, VPU_RDONLY); // XXXvpu
	const fpnum_t * restrict _bias = bias_base;
	const size_t chan_len = tensor_get_cvolume(t);

	for (unsigned c = 0; c < bias_count; c++) {
		vpu_addr_t vc = tensor_get_chan(t, item, c);
		vec_xaddc(&vc, chan_len, _bias[c]);
	}
	vpu_mem_unmap(bias, bias_base);
}

/*
 * conv_forward: forward propagation of the convolutional layer.
 *
 * Convolution
 *
 * A convolution is an application of a filter (kernel) to an input that
 * results in an activation (feature map).  Convolving is basically applying
 * a matrix with weights on an input matrix.
 *
 * Technically, convolution operation is implemented as a mathematical
 * cross-correlation operation (sliding dot product) which measures the
 * similarity between two series / vectors.  Note: true convolution
 * (unlike cross-correlation) is commutative and associative.
 *
 * The elements in spatial block are multiplied against the weights and then
 * summed to produce the elements of the output matrix.
 *
 * Basic illustration:
 *
 *   5x5 image    3x3 kernel    output
 *
 *   1 1 1 1 1    1 0 1         11 16 11
 *   1 4 4 4 1    1 0 1         12 20 12
 *   1 2 3 4 1    1 0 1          9 14  9
 *   1 2 2 4 1
 *   1 1 1 1 1
 *
 * This is assuming the stride of 1 and no padding.  Stride specifies by
 * how many units to shift.  Padding is used to retain the input shape.
 *
 * Formula:
 *
 *   O_{i,j} = ∑ ∑ W_{x,y} · X_{i+x,j+y} + b
 *             x y
 *
 * Note: for a single channel, stride 1, no padding and cross-correlation.
 */
__hot_func static int
conv_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *wp)
{
	conv_layer_t * const layer = ctx;
	const unsigned ksize = layer->kernel_size;
	const unsigned padding = layer->padding;
	const unsigned stride = layer->stride;
	const unsigned dilation = layer->dilation;
	const weights_param_t w = weights_get(wp, W_PARAM_WEIGHTS);
	weights_param_t b = weights_get(wp, W_PARAM_BIAS);
	tensor_t *cols = layer->cols;

	/*
	 * im2col: rearrange the spatial blocks into the columns of a matrix.
	 *
	 * Note: this is also required for 1x1 kernels whenever the stride
	 * or padding is non-trivial, since the output spatial size would
	 * then differ from the input's; im2col() handles ksize == 1 fine.
	 */
	im2col(in, ksize, stride, padding, dilation, cols);

	for (unsigned item = 0; item < in->batch_size; item++) {
		const matrix_t kernel_m = {
			.rows = layer->filters,
			.columns = w.size / layer->filters,
			.values = w.values,
		};
		const matrix_t col_m = {
			.rows = cols->dims.height * cols->dims.nchan,
			.columns = cols->dims.width,
			.values = tensor_get_item(cols, item),
		};
		matrix_t out_m = {
			.rows = kernel_m.rows,
			.columns = col_m.columns,
			.values = tensor_get_item(out, item),
		};
		int ret;

		ASSERT(matrix_size(&out_m) == tensor_get_ivolume(out));

		/*
		 * 1. Convolve.
		 *
		 * We have all the receptive fields ("patches") for the
		 * convolution arranged as columns and we will treat the
		 * weights as a vector.  Consider the above example of
		 * 5x5 image and 3x3 kernel.  In such case, we have the
		 * W (1x9) matrix and the X (9x9) matrix:
		 *
		 *   W = [ W_1, W_2, W_3, .. W9 ]
		 *
		 *       +-                   -+
		 *       | P_11, P_21, .. P_91 |
		 *       | P_12, P_22, .. P_92 |
		 *       | P_13, P_23, .. P_93 |
		 *   X = |         ...         |
		 *       |         ...         |
		 *       |         ...         |
		 *       | P_19, P_29, .. P_99 |
		 *       +-                   -+
		 *
		 * This allows us to use GEMM for matrix multiplication:
		 *
		 *   Y = W · X  (where Y is 1x9 matrix)
		 *
		 *   Y = [ W_1*P_11 + W_2*P_12 + W_3*P_13 + ... + W_9 * P_19,
		 *         W_1*P_21 + W_2*P_22 + W_3*P_23 + ... + W_9 * P_29,
		 *         ...
		 *         W_1*P_91 + W_2*P_92 + W_3*P_93 + ... + W_9 * P_99 ]
		 *
		 * The channels (and thus filters) are stacked together,
		 * i.e. they are just added as new rows.
		 */
		ret = vec_matmul(&kernel_m, &col_m, &out_m, MATRIX_DEF);
		ASSERT(ret == 0); (void)ret;

		/*
		 * 2. Add bias.
		 */
		if (b.size) {
			ASSERT(b.size == layer->filters);
			ASSERT(b.size == out->dims.nchan);
			conv_add_bias(out, item, &b.values, b.size);
		}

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
 * conv_backprop: backpropagation of the convolutional layer.
 *
 * Inputs
 *
 * - Upstream gradient ∂L/∂O: is a loss gradient from the previous layer.
 * It represents the derivative of the loss function output (scalar L)
 * w.r.t. the previous backprop layer's output (O).
 *
 * - Backpropagation will require the original input X and weights W,
 * which are saved during the forward propagation.
 *
 * Gradients (derivatives to compute)
 *
 * There are the following gradients to compute: for the input (∂L/∂X),
 * weights (∂L/∂W) and bias (∂L/∂B).  The gradient computation is done
 * using the partial differentiation and the chain rule.
 *
 * The chain rule: multiply the upstream gradient with the gradients of
 * the layer.  Therefore, the derivative of the upstream gradient w.r.t.
 * filter is:
 *
 *   ∂L     ∂O     ∂L
 *   ——  =  ——  *  ——  ;  analogous formula for input X and bias B
 *   ∂W     ∂W     ∂O
 *
 * Where, for example, if the kernel is 3x3, then:
 *
 *          +-          -+
 *   ∂O     | X_11, X_12 |
 *   ——  =  |            |
 *   ∂W     | X_21, X_22 |
 *          +-          -+
 *
 * Because, per forward-feed convolution (see the formula in the
 * description of the conv_forward() function above):
 *
 *   O_11 = W_11*X_11 + W_12*X_12 + W_21*X_21 + W_22*X_22
 *
 *   ∂O/∂W_11 = X_11
 *   .. and so on ..
 *
 * These partial derivatives involve Jacobian matrices, which are not
 * efficient to compute.  Instead, the derivatives can be computed as
 * another convolution operation.  To compute ∂L/∂W, we will describe
 * the computation of the partial derivative for each element of W.
 * It can be interpreted as a measurement of how the change in a single
 * weight affects the output of the loss function L.
 *
 * Definition:
 *
 *      ∂L                ∂L      ∂O_{i,j}             ∂L
 *   ————————  =  ∑ ∑  ———————— · ————————  =  ∑ ∑  ———————— · X_{i+x,j+y}
 *   ∂W_{x,y}     i j  ∂O_{i,j}   ∂W_{x,y}     i j  ∂O_{i,j}
 *
 *   W_{x,y}  - a single kernel weight, where x,y ∈ {0, ..., K−1}
 *   i,j      - output coordinates, i ∈ {0,..., H−K}, j ∈ {0,...,W−K},
 *              i.e. it is for a single channel
 *
 * Therefore, it can be expressed as:
 *
 *   ∂L           (            ∂L  )
 *   ——  =  conv  (  input X,  ——  )
 *   ∂W           (            ∂O  )
 *
 * Practical and efficient implementation
 *
 * Instead of computing complex Jacobian matrices, the ∂L/∂X derivative
 * computation is implemented as a full convolution, leveraging the general
 * matrix multiplication (GEMM) (Chellapilla et al, 2006).  Full convolution
 * or transpose convolution means a convolution with the transformation to
 * revert back to the original shape of the input.  Consider the forward
 * propagation which is implemented as two computations:
 *
 *   1) X_col = im2col(X)
 *   2) Y = W · X_col
 *
 * Therefore, the derivative can be defined as a reverse of these:
 *
 * - Derivative of matrix multiplication (W · X_col) in step 2.  This is
 * essentially equivalent to backpropagation in linear layer i.e. see the
 * linear_backprop() function for explanation.
 *
 * - Derivative of the im2col() in step 1.  It is implemented using the
 * col2im() function which reverts to the original shape and sums the
 * values of the contributing elements.
 *
 * Output
 *
 * This function returns the downstream gradient, which is a derivative
 * of loss w.r.t. current layer's input (∂L/∂X).
 */
static int
conv_backprop(void *ctx, const layer_iter_t *, tensor_t *upstream_grad,
    tensor_t *downstream_grad, weights_t *grads)
{
	conv_layer_t * const layer = ctx;
	tensor_t *x = layer->backprop.in;  // X (original input)
	weights_param_t w = weights_get(layer->backprop.w, W_PARAM_WEIGHTS);
	weights_param_t w_grad = weights_get(grads, W_PARAM_WEIGHTS);
	weights_param_t b_grad = weights_get(grads, W_PARAM_BIAS);
	vpu_addr_t b_grad_acc = weights_get_accbuf(grads, W_PARAM_BIAS);
	tensor_t *x_cols = layer->backprop.x_cols;
	tensor_t *dx_cols = layer->backprop.dx_cols;

	/*
	 * Get im2col(X) for convolution with ∂L/∂O.
	 */
	im2col(x, layer->kernel_size, layer->stride, layer->padding,
	    layer->dilation, x_cols);

	ASSERT(x->dims.nchan == x_cols->dims.nchan);
	ASSERT(x_cols->dims.height * x_cols->dims.nchan * layer->filters == w.size);
	ASSERT(upstream_grad->dims.nchan == layer->filters);

	for (unsigned item = 0; item < upstream_grad->batch_size; item++) {
		const matrix_t dl_m = {
			/*
			 * Reshape: ∂L/∂O is flattened into HxW vectors,
			 * where channels are stacked up together as rows.
			 */
			.rows = upstream_grad->dims.nchan,
			.columns = tensor_get_cvolume(upstream_grad),
			.values = tensor_get_item(upstream_grad, item),
		};
		const matrix_t w_m = {
			/*
			 * Reshape: kernel W is flattened into C_in · K²
			 * vectors where filters are stacked up together
			 * as rows.  This matrix will then get transposed.
			 */
			.rows = layer->filters,
			.columns = w.size / layer->filters,
			.values = w.values,
		};
		const matrix_t col_m = {
			/*
			 * im2col output is (C · K²) x (H_out · W_out).
			 *
			 * im2col rows are basically the X_{i+x,j+y} sets.
			 * This matrix will be transposed in order to
			 * multiply these X values with the flattened rows
			 * of ∂L/∂O values.
			 *
			 * Reshape: just stacking up the channels as rows.
			 */
			.rows = x_cols->dims.nchan * x_cols->dims.height,
			.columns = x_cols->dims.width,
			.values = tensor_get_item(x_cols, item),
		};
		matrix_t dw_m = {
			/*
			 * ∂L/∂W buffer.  Optimization: use the accumulator
			 * buffer, except for the very first batch item.
			 */
			.rows = dl_m.rows,
			.columns = col_m.rows,
			.values = item ?
			    weights_get_accbuf(grads, W_PARAM_WEIGHTS) :
			    weights_get_values(grads, W_PARAM_WEIGHTS),
		};
		matrix_t dx_m = {
			// Reshape
			.rows = dx_cols->dims.height * dx_cols->dims.nchan,
			.columns = dx_cols->dims.width,
			.values = tensor_get_item(dx_cols, item),
		};

		ASSERT(matrix_size(&w_m) == w.size);
		ASSERT(matrix_size(&dw_m) == w.size);

		/*
		 * Calculating the ∂L/∂W derivative.
		 */
		if (vec_matmul(&dl_m, &col_m, &dw_m, MATRIX_B_T) != 0) {
			return -1;
		}
		if (item) {
			ASSERT(matrix_size(&dw_m) == w_grad.size);
			vec_xadd(&w_grad.values, &dw_m.values, w_grad.size);
		}

		/*
		 * Calculating the ∂L/∂B derivative.
		 *
		 *	∂L/∂B = ∑ ∂L/∂O
		 *
		 * Note: we sum into the accumulator buffer and then add.
		 */
		for (unsigned c = 0; c < upstream_grad->dims.nchan; c++) {
			vpu_addr_t dl = tensor_get_chan(upstream_grad, item, c);
			const size_t clen = tensor_get_cvolume(upstream_grad);
			vpu_addr_t b_grad_c = vpu_mem_addr_at(&b_grad_acc, c);
			vec_sum(&dl, clen, &b_grad_c);
		}
		vec_xadd(&b_grad.values, &b_grad_acc, b_grad.size);

		/*
		 * Calculating the ∂L/∂X derivative (before reshape).
		 *
		 * This becomes the downstream gradient, passed to the
		 * subsequent layer as its ∂L/∂O input.
		 */
		if (downstream_grad) {
			if (vec_matmul(&w_m, &dl_m, &dx_m, MATRIX_A_T) != 0) {
				return -1;
			}
		}

		vpu_flush();
	}

	if (downstream_grad) {
		/*
		 * Produce ∂L/∂X in its original shape.
		 */
		ASSERT(tensor_eq_dims(&downstream_grad->dims, &x->dims));
		col2im(dx_cols, layer->kernel_size, layer->stride,
		    layer->padding, layer->dilation, downstream_grad);
		vpu_flush();
	}

	return 0;
}

static void
conv_symbolic_descr(const void *ctx, FILE *fp)
{
	const conv_layer_t *layer = ctx;
	const unsigned ks = layer->kernel_size;

	fprintf(fp, "%ux%u", ks, ks);
	if (layer->filters)
		fprintf(fp, "x%u", layer->filters);
	if (layer->padding)
		fprintf(fp, "-p%u", layer->padding);
	if (layer->stride)
		fprintf(fp, "-s%u", layer->stride);
}

static void __constructor
conv_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "conv2d",
		.flags = LI_GRADS_ACCBUF,
		.create = conv_create,
		.destroy = conv_destroy,
		.init = conv_init,
		.init_back_prop = conv_init_backprop,
		.calc_params = conv_calc_params,
		.forw_prop = conv_forward,
		.back_prop = conv_backprop,
		.get_symbolic_descr = conv_symbolic_descr,
	};
	layer_ops_register(&ops);
}
