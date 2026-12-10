/*
 * All contributions by the University of California:
 * Copyright (c) 2014-2017 The Regents of the University of California (Regents)
 * All rights reserved.
 *
 * All other contributions:
 * Copyright (c) 2014-2017, the respective contributors
 * All rights reserved.
 *
 * Caffe uses a shared copyright model: each contributor holds copyright over
 * their contributions to Caffe. The project versioning records all such
 * contribution and copyright details. If a contributor wants to further mark
 * their specific copyright on a particular contribution, they should indicate
 * their copyright solely in the commit message of the change when it is
 * committed.
 *
 * LICENSE
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
 * ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * im2col implementation taken from the Berkeley Vision's Caffe.
 *
 * Basic illustration
 *
 * Suppose we are performing convolution using 5x5 image and 2x2 kernel.
 * Assuming stride 1 and no padding, the inputs before applying the kernel
 * would look as follows:
 *
 *      5x5 image   in.1  in.2  in.3  in.4  in.5  in.6  .. in.n
 *
 *      1 1 1 1 1   1 1   1 1   1 1   1 1   1 4   4 4
 *      1 4 4 4 1   1 4   4 4   4 4   4 1   1 2   2 3
 *      1 2 3 4 1
 *      1 2 2 4 1
 *      1 1 1 1 1
 *
 * The im2col function arranges these inputs such that they are in columns:
 *
 *      1 1 1 1 1 4  ..  4
 *      1 1 1 1 4 4  ..  1
 *      1 4 4 4 1 2  ..  1
 *      4 4 4 1 2 3  ..  1
 *
 *      ^
 *      |
 *      +- in.1 is in the first column
 *
 * Multiple channels are stacked together i.e. appended as new rows.
 *
 * This allows us to perform the convolution operation using the matrix
 * multiplication, leveraging heavily-optimized GEMM operations.
 */

#include <stdio.h>
#include <string.h>

#define	_IM2COL_IMPL_PRIVATE
#include "nn_impl.h"
#include "layer.h"
#include "layerops.h"
#include "tensor.h"
#include "vpu_impl.h"
#include "vpu_cpu_impl.h"
#include "utils.h"

typedef void (*im2col_op_t)(fpnum_t * restrict, unsigned, unsigned,
    unsigned, unsigned, unsigned, unsigned, fpnum_t * restrict);

/*
 * calc_spatial_dim: compute the output size (how many neurons would fit
 * in the result) for one of the dimensions.
 *
 *	n - input volume size (n x n)
 *	k - receptive field (kernel) size
 *	p - padding (space around the input)
 *	s - stride
 *	d - dilation
 */
unsigned
calc_spatial_dim(unsigned n, unsigned k, unsigned p, unsigned s, unsigned d)
{
	const unsigned dk = d * (k - 1) + 1;
	return (n + (2 * p) - dk) / s + 1;
}

/*
 * tconv_calc_dim: compute the output size for the transpose convolution.
 *
 * These (hyper)parameters should represent the parameters applied on the
 * original input.  The function calculates the reverse output shape.
 */
unsigned
tconv_calc_dim(unsigned n, unsigned k, unsigned p, unsigned s, unsigned d)
{
	const unsigned dk = d * (k - 1) + 1;
	return ((n - 1) * s) + dk - (2 * p);
}

__always_inline static inline void
set_col_pixel(fpnum_t * restrict im, unsigned height, unsigned width,
    unsigned row, unsigned col, unsigned chan, unsigned pad,
    fpnum_t * restrict col_v)
{
	/*
	 * Note: this would overflow when padding is used.  We rely on the
	 * unsigned type to avoid checking for negative values.
	 */
	row -= pad;
	col -= pad;

	*col_v = (row >= height || col >= width) ?
	    0 : im[col + width * (row + height * chan)];
}

__always_inline static inline void
set_im_pixel(fpnum_t * restrict im, unsigned height, unsigned width,
    unsigned row, unsigned col, unsigned chan, unsigned pad,
    fpnum_t * restrict col_v)
{
	/*
	 * Note: this would overflow when padding is used.  We rely on the
	 * unsigned type to avoid checking for negative values.
	 */
	row -= pad;
	col -= pad;

	if (row >= height || col >= width) {
		return;
	}
	im[col + width * (row + height * chan)] += *col_v;
}

__always_inline static inline void
im2col_common(fpnum_t * restrict im, const unsigned height,
    const unsigned width, const unsigned chans, const unsigned k_height,
    const unsigned k_width, const unsigned stride, const unsigned pad,
    const unsigned dilation, im2col_op_t operation, fpnum_t * restrict cols)
{
	const unsigned height_col = calc_spatial_dim(height, k_height,
	    pad, stride, dilation);
	const unsigned width_col = calc_spatial_dim(width, k_width,
	    pad, stride, dilation);
	const unsigned chan_col = chans * (k_height * k_width);

	for (unsigned c = 0; c < chan_col; c++) {
		const unsigned w_off = c % k_width;
		const unsigned h_off = (c / k_width) % k_height;
		const unsigned c_im = c / k_height / k_width;

		for (unsigned h = 0; h < height_col; h++) {
			for (unsigned w = 0; w < width_col; w++) {
				const unsigned im_row =
				    (h_off * dilation) + h * stride;
				const unsigned im_col =
				    (w_off * dilation) + w * stride;
				const unsigned col_idx =
				    (height_col * c + h) * width_col + w;

				operation(im, height, width, im_row, im_col,
				    c_im, pad, &cols[col_idx]);
			}
		}
	}
}

/*
 * im2col_check_dims: validate that the column tensor has the shape which
 * im2col() would produce for the given image tensor.
 */
void
im2col_check_dims(const tensor_t *im, const unsigned ksize,
    const unsigned stride, const unsigned pad, const unsigned dilation,
    const tensor_t *col __unused)
{
	const tensor_dims_t *im_dims = &im->dims;
	const unsigned col_height __unused = calc_spatial_dim(
	    im_dims->height, ksize, pad, stride, dilation);
	const unsigned col_width __unused = calc_spatial_dim(
	    im_dims->width, ksize, pad, stride, dilation);

	// Batch sizes and channels must match.
	ASSERT(col->batch_size == im->batch_size);
	ASSERT(col->dims.nchan == im_dims->nchan);

	// Check that the output tensor has the correct dimensions.
	ASSERT(col->dims.height == ksize * ksize);
	ASSERT(col->dims.width == col_height * col_width);
}

/*
 * im2col: convert the image to columns, where each column is a "patch"
 * i.e. the receptive field used as an input for each convolution step.
 *
 * => Takes an input of height, width and channels (e.g. RGB).
 * => Produces a matrix of (C*K^2) rows and (H*W) columns.
 */
__hot_func static void
cpu_im2col(tensor_t *im, const unsigned ksize, const unsigned stride,
    const unsigned pad, const unsigned dilation, tensor_t *col)
{
	const tensor_dims_t *im_dims = &im->dims;

	im2col_check_dims(im, ksize, stride, pad, dilation, col);

	for (unsigned item = 0; item < im->batch_size; item++) {
		const vpu_addr_t vim = tensor_get_item(im, item);
		const vpu_addr_t vcol = tensor_get_item(col, item);
		fpnum_t * restrict im_v = vpu_addr_to_ptr(&vim);
		fpnum_t * restrict col_v = vpu_addr_to_ptr(&vcol);

		im2col_common(im_v, im_dims->height, im_dims->width,
		    im_dims->nchan, ksize, ksize, stride, pad, dilation,
		    set_col_pixel, col_v);
	}
}

/*
 * col2im: inverse of the im2col() function, used in backpropagation,
 * to produce the original shape.  It does not guarantee that the actual
 * values would be identical to the original input.
 *
 * Note: col2im corresponds to the derivative of im2col, therefore the
 * values should be summed.
 */
__hot_func static void
cpu_col2im(tensor_t *col, const unsigned ksize, const unsigned stride,
    const unsigned pad, const unsigned dilation, tensor_t *im)
{
	const tensor_dims_t *im_dims = &im->dims;
	const vpu_addr_t vals = tensor_get_vals(im);
	fpnum_t *v;

	/*
	 * Validate that the input tensor passed to im2col() would produce
	 * the shape equal to the provided output tensor.
	 */
	im2col_check_dims(im, ksize, stride, pad, dilation, col);

	// Clear the output tensor, as we will perform addition.
	v = vpu_addr_to_ptr(&vals);
	memset(v, 0, tensor_get_nbytes(im));

	for (unsigned item = 0; item < col->batch_size; item++) {
		const vpu_addr_t vcol = tensor_get_item(col, item);
		const vpu_addr_t vim = tensor_get_item(im, item);
		fpnum_t * restrict col_v = vpu_addr_to_ptr(&vcol);
		fpnum_t * restrict im_v = vpu_addr_to_ptr(&vim);

		im2col_common(im_v, im_dims->height, im_dims->width,
		    im_dims->nchan, ksize, ksize, stride, pad, dilation,
		    set_im_pixel, col_v);
	}
}

/*
 * Dispatch to the CPU or GPU implementation, depending on the VPU.
 */

void
im2col(tensor_t *im, const unsigned ksize, const unsigned stride,
    const unsigned pad, const unsigned dilation, tensor_t *col)
{
	const im2col_ops_t *ops = vpu_get_ops(V_IM2COL_OPS);
	ops->im2col(im, ksize, stride, pad, dilation, col);
}

void
col2im(tensor_t *col, const unsigned ksize, const unsigned stride,
    const unsigned pad, const unsigned dilation, tensor_t *im)
{
	const im2col_ops_t *ops = vpu_get_ops(V_IM2COL_OPS);
	ops->col2im(col, ksize, stride, pad, dilation, im);
}

static void __constructor_p(1000)
im2col_cpu_ops_register(void)
{
	static const im2col_ops_t im2col_cpu_ops = {
		.im2col		= cpu_im2col,
		.col2im		= cpu_col2im,
	};
	vpu_register_ops(VPU_CPU, V_IM2COL_OPS, &im2col_cpu_ops, NULL);
}
