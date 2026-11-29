/*
 * Unit tests: convolution layer.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "matrix.h"
#include "tensor.h"
#include "layer.h"
#include "utils.h"

#include "helpers.h"

static void
conv_basic_test(void)
{
	// Input image (matrix)
	static const fpnum_t m[5][5] = {
		{ 1, 1, 1, 1, 1 },
		{ 1, 4, 4, 4, 1 },
		{ 1, 2, 3, 4, 1 },
		{ 1, 2, 2, 4, 1 },
		{ 1, 1, 1, 1, 1 },
	};
	// Kernel (filter)
	static const fpnum_t k[3][3] = {
		{ 1, 0, 1 },
		{ 1, 0, 1 },
		{ 1, 0, 1 },
	};
	// Expected output (result)
	static const fpnum_t e[3][3] = {
		{ 11, 16, 11 },
		{ 12, 20, 12 },
		{  9, 14,  9 },
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 1,
		.kernel_size = 3,
		.stride = 1,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(1, 1, 5, 5, VEC(m));
	weights_t *w = create_weights(VEC(k), sizeof(k), NULL, 0);
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 1, 1, 3, 3);
}

static void
conv_pad_test(void)
{
	// Input image (matrix)
	static const fpnum_t m[5][5] = {
		{ 1, 1, 1, 1, 1 },
		{ 1, 4, 4, 4, 1 },
		{ 1, 2, 3, 4, 1 },
		{ 1, 2, 2, 4, 1 },
		{ 1, 1, 1, 1, 1 },
	};
	// Kernel (filter)
	static const fpnum_t k[3][3] = {
		{ 1, 0, 1 },
		{ 1, 0, 1 },
		{ 1, 0, 1 },
	};
	// Expected output (result)
	static const fpnum_t e[5][5] = {
		{ 5,  7, 10,  7,  5 },
		{ 7, 11, 16, 11,  9 },
		{ 8, 12, 20, 12, 12 },
		{ 5,  9, 14,  9,  9 },
		{ 3,  5,  8,  5,  5 }
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 1,
		.kernel_size = 3,
		.stride = 1,
		.padding = 1,
	};
	tensor_t *in = create_test_tensor(1, 1, 5, 5, VEC(m));
	weights_t *w = create_weights(VEC(k), sizeof(k), NULL, 0);
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 1, 1, 5, 5);
}

static void
conv_stride_test(void)
{
	static const fpnum_t m[4][4] = {
		{ 1, 2, 3, 4 },
		{ 1, 2, 3, 4 },
		{ 1, 2, 3, 4 },
		{ 1, 2, 3, 4 },
	};
	static const fpnum_t k[2][2] = {
		{ 0, 1 },
		{ 1, 0 },
	};
	static const fpnum_t e[2][2] = {
		{ 3, 7 },
		{ 3, 7 },
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 1,
		.kernel_size = 2,
		.stride = 2,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(1, 1, 4, 4, VEC(m));
	weights_t *w = create_weights(VEC(k), sizeof(k), NULL, 0);
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 1, 1, 2, 2);
}

static void
conv_pad_stride_test(void)
{
	// Input image (matrix)
	static const fpnum_t m[5][5] = {
		{ 3, 3, 2, 1, 0 },
		{ 0, 0, 1, 3, 1 },
		{ 3, 1, 2, 2, 3 },
		{ 2, 0, 0, 2, 2 },
		{ 2, 0, 0, 0, 1 },
	};
	// Kernel (filter)
	static const fpnum_t k[3][3] = {
		{ 0, 1, 2 },
		{ 2, 2, 0 },
		{ 0, 1, 2 },
	};
	// Expected output (result)
	static const fpnum_t e[3][3] = {
		{ 6, 17,  3 },
		{ 8, 17, 13 },
		{ 6,  4,  4 },
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 1,
		.kernel_size = 3,
		.stride = 2,
		.padding = 1,
	};
	tensor_t *in = create_test_tensor(1, 1, 5, 5, VEC(m));
	weights_t *w = create_weights(VEC(k), sizeof(k), NULL, 0);
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 1, 1, 3, 3);
}

static void
conv_chan_filter_test(void)
{
	// Input tensor
	static const fpnum_t t[2][1][3][3] = {
		// 2 batch items
		{
			// 1 channel
			{
				{ 3, 3, 2 },
				{ 0, 0, 1 },
				{ 3, 1, 2 },
			},
		},
		{
			{
				{ 0, 1, 2 },
				{ 0, 1, 2 },
				{ 0, 1, 2 },
			},
		},
	};
	static const fpnum_t k[3][1][2][2] = {
		// 3 filters (output channels)
		{
			// 1 input channel
			{
				{ 1, 1 },
				{ 0, 0 },
			},
		},
		{
			{
				{ 1, 0 },
				{ 0, 1 },
			},
		},
		{
			{
				{ 0, 1 },
				{ 1, 0 },
			},
		},
	};
	static const fpnum_t b[3] = {
		-1, 0, 1
	};
	static const fpnum_t e[2][3][2][2] = {
		{
			{
				{ 5, 4 },
				{-1, 0 },
			},
			{
				{ 3, 4 },
				{ 1, 2 },
			},
			{
				{ 4, 3 },
				{ 4, 3 },
			},
		},
		{
			{
				{ 0, 2 },
				{ 0, 2 },
			},
			{
				{ 1, 3 },
				{ 1, 3 },
			},
			{
				{ 2, 4 },
				{ 2, 4 },
			},
		},
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 3,
		.kernel_size = 2,
		.stride = 1,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(2, 1, 3, 3, VEC(t));
	weights_t *w = create_weights(VEC(k), sizeof(k), VEC(b), sizeof(b));
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 2, 3, 2, 2);
}

static void
conv_batch_test(void)
{
	// Input tensor
	static const fpnum_t t[2][3][5][5] = {
		// batch item 1
		{
			// channel 1
			{
				{ 3, 3, 2, 1, 0 },
				{ 0, 0, 1, 3, 1 },
				{ 3, 1, 2, 2, 3 },
				{ 2, 0, 0, 2, 2 },
				{ 2, 0, 0, 0, 1 },
			},
			// channel 2
			{
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
			},
			// channel 3
			{
				{ -2,-1, 0, 1, 2 },
				{  0, 0, 0, 0, 0 },
				{  0, 0, 1, 0, 0 },
				{  9, 0, 0, 7, 0 },
				{  0, 8, 0, 0, 0 },
			},
		},
		// batch item 2
		{
			{
				{ 0, 3, 2, 1, 0 },
				{ 0, 0, 1, 3, 1 },
				{ 3, 1, 2, 2, 3 },
				{ 2, 0, 0, 2, 2 },
				{ 2, 0, 0, 0, 1 },
			},
			{
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
				{ 0, 1, 2, 3, 4 },
			},
			{
				{ -2,-1, 0, 1, 2 },
				{  0, 0, 1, 0, 0 },
				{  0, 1, 0, 1, 0 },
				{  9, 0, 1, 7, 0 },
				{  3, 8, 0, 0, 0 },
			},
		},
	};
	static const fpnum_t k[3][3][3][3] = {
		// 3 filters
		{
			// 3 input channels
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 0, 1, 2 },
			},
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 0, 1, 2 },
			},
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 0, 1, 2 },
			}
		},
		{
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 1, 1, 2 },
			},
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 1, 1, 2 },
			},
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 1, 1, 2 },
			}
		},
		{
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 2, 1, 2 },
			},
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 2, 1, 2 },
			},
			{
				{ 0, 1, 2 },
				{ 2, 2, 0 },
				{ 2, 1, 2 },
			}
		},
	};
	static const fpnum_t b[3] = {
		-1, 0, 1
	};
	static const fpnum_t e[2][3][3][3] = {
		{
			{
				{ 3, 28, 26},
				{20, 54, 34},
				{16, 47, 21}
			},
			{
				{ 4, 30, 33},
				{21, 56, 47},
				{17, 48, 22}
			},
			{
				{ 5, 32, 40},
				{22, 58, 60},
				{18, 49, 23}
			},
		},
		{
			{
				{-3, 29, 26},
				{20, 56, 36},
				{22, 48, 21}
			},
			{
				{-2, 31, 33},
				{21, 58, 49},
				{23, 49, 22}
			},
			{
				{-1, 33, 40},
				{22, 60, 62},
				{24, 50, 23},
			},
		},
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 3,
		.kernel_size = 3,
		.stride = 2,
		.padding = 1,
	};
	tensor_t *in = create_test_tensor(2, 3, 5, 5, VEC(t));
	weights_t *w = create_weights(VEC(k), sizeof(k), VEC(b), sizeof(b));
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 2, 3, 3, 3);
}

int
main(void)
{
	conv_basic_test();
	conv_pad_test();
	conv_stride_test();
	conv_pad_stride_test();
	conv_chan_filter_test();
	conv_batch_test();
	puts("OK");
	return 0;
}
