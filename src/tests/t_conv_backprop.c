/*
 * Unit tests: convolution layer backpropagation.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "matrix.h"
#include "tensor.h"
#include "layer.h"
#include "layerops.h"
#include "utils.h"

#include "helpers.h"

static void
conv_backprop_test_1(void)
{
	static const fpnum_t x[3][3] = {
		{ 2,-3, 4 },
		{ 1,-1, 2 },
		{-1, 2, 3 },
	};
	static const fpnum_t k[2][2] = {
		{ 3, -1 },
		{ 4, -2 },
	};
	static const fpnum_t l[2][2] = {
		{ 3, -2 },
		{ 1, -1 },
	};
	static const fpnum_t x_grad[3][3] = {
		{  9, -9, 2 },
		{ 15,-18, 5 },
		{  4, -6, 2 },
	};
	static const fpnum_t w_grad[2][2] = {
		{ 14, -20 },
		{  2,  -8 },
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 1,
		.kernel_size = 2,
		.stride = 1,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(1, 1, 3, 3, VEC(x));
	weights_t *w = create_weights(VEC(k), sizeof(k), NULL, 0);
	tensor_t *loss = create_test_tensor(1, 1, 2, 2, VEC(l));
	run_layer_backprop_test(&spec, in, w, loss,
	    VEC(x_grad), sizeof(x_grad), w_grad, sizeof(w_grad), NULL);
}

static void
conv_backprop_test_2(void)
{
	static const fpnum_t x[2][1][3][3] = {
		// 2 batch items, 1 channel
		{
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
	static const fpnum_t l[2][3][2][2] = {
		{
			{
				{ 0,-1 },
				{ 2, 0 },
			},
			{
				{ 1, 0 },
				{-2, 0 },
			},
			{
				{ 0,-2 },
				{ 0, 3 },
			},
		},
		{
			{
				{ 1, 0 },
				{ 0, 1 },
			},
			{
				{ 0,-1 },
				{-1, 0 },
			},
			{
				{ 1, 1 },
				{ 1, 1 },
			}
		},
	};
	static const fpnum_t x_grad[2][1][3][3] = {
		{
			{
				{ 1, -2,  0 },
				{ 2,  0,  3 },
				{-2,  3,  0 },
			}
		},
		{
			{
				{ 0,  1, -1 },
				{ 1,  1,  2 },
				{-1,  1,  0 },
			},
		},
	};
	static const fpnum_t w_grad[3][1][2][2] = {
		{
			{
				{ 1, 2 },
				{-2, 6 },
			},
		},
		{
			{
				{ 0, 0 },
				{-1,-5 },
			},
		},
		{
			{
				{ 1, 5 },
				{-1, 6 },
			},
		}
	};
	static const fpnum_t b_grad[3] = {
		3, -3, 5
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 3,
		.kernel_size = 2,
		.stride = 2,
		.padding = 1,
	};
	tensor_t *in = create_test_tensor(2, 1, 3, 3, VEC(x));
	weights_t *w = create_weights(VEC(k), sizeof(k), VEC(b), sizeof(b));
	tensor_t *loss = create_test_tensor(2, 3, 2, 2, VEC(l));
	run_layer_backprop_test(&spec, in, w, loss,
	    VEC(x_grad), sizeof(x_grad), w_grad, sizeof(w_grad),
	    b_grad, sizeof(b_grad), NULL);
}

static void
conv_backprop_test_3(void)
{
	static const fpnum_t x[4][4] = {
		{ 1, 2, 0, 1 },
		{ 3,-1, 2, 0 },
		{ 0, 1, 1, 2 },
		{-1, 2, 0, 1 },
	};
	static const fpnum_t k[3][3] = {
		{ 1, 0,-1 },
		{ 2, 1, 0 },
		{-1, 1, 2 },
	};
	static const fpnum_t l[2][2] = {
		{ 1,-2 },
		{ 3, 1 },
	};
	static const fpnum_t x_grad[4][4] = {
		{ 1, -2, -1,  2 },
		{ 5, -2, -5, -1 },
		{ 5,  8,  1, -4 },
		{-3,  2,  7,  2 },
	};
	static const fpnum_t w_grad[3][3] = {
		{ 5,  1,  4 },
		{ 6, -1,  7 },
		{-3,  5, -2 },
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 1,
		.kernel_size = 3,
		.stride = 1,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(1, 1, 4, 4, VEC(x));
	weights_t *w = create_weights(VEC(k), sizeof(k), NULL, 0);
	tensor_t *loss = create_test_tensor(1, 1, 2, 2, VEC(l));
	run_layer_backprop_test(&spec, in, w, loss,
	    VEC(x_grad), sizeof(x_grad), w_grad, sizeof(w_grad), NULL);
}

static void
conv_backprop_test_4(void)
{
	static const fpnum_t x[2][4][4] = {
		// 2 input channels
		{
			{  1,  2,  3,  4 },
			{  5,  6,  7,  8 },
			{  9, 10, 11, 12 },
			{ 13, 14, 15, 16 },
		},
		{
			{ 2, -1, 3, 0 },
			{ 1, 4, -2, 5 },
			{ 0, 2, 1, -3 },
			{ 4, -1, 2, 1 },
		},
	};
	static const fpnum_t k[3][2][1][1] = {
		// 3 filters, 2 input channels, 1x1 kernel
		{ { {   1 } }, { {  -1 } } },
		{ { { 0.5 } }, { { 0.5 } } },
		{ { {   2 } }, { {   0 } } },
	};
	static const fpnum_t b[3] = {
		0.5, -1, 0
	};
	static const fpnum_t l[3][2][2] = {
		{ {  1, -1 }, { 2, 0.5 } },
		{ { 0.5, 1 }, {-1,   2 } },
		{ {-0.5, 1 }, { 1,  -1 } },
	};
	static const fpnum_t x_grad[2][4][4] = {
		{
			{ 0.25, 0, 1.5, 0 },
			{    0, 0,   0, 0 },
			{  3.5, 0,-0.5, 0 },
			{    0, 0,   0, 0 },
		},
		{
			{-0.75, 0, 1.5, 0 },
			{    0, 0,   0, 0 },
			{ -2.5, 0, 0.5, 0 },
			{    0, 0,   0, 0 },
		},
	};
	static const fpnum_t w_grad[3][2][1][1] = {
		{ { { 21.5 } }, { {-0.5 } } },
		{ { { 16.5 } }, { {   6 } } },
		{ { {  0.5 } }, { {   1 } } },
	};
	static const fpnum_t b_grad[3] = {
		2.5, 2.5, 0.5
	};
	const layer_spec_t spec = {
		.type = "conv2d",
		.filters = 3,
		.kernel_size = 1,  // 1x1 convolution
		.stride = 2,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(1, 2, 4, 4, VEC(x));
	weights_t *w = create_weights(VEC(k), sizeof(k), VEC(b), sizeof(b));
	tensor_t *loss = create_test_tensor(1, 3, 2, 2, VEC(l));
	run_layer_backprop_test(&spec, in, w, loss,
	    VEC(x_grad), sizeof(x_grad), w_grad, sizeof(w_grad),
	    b_grad, sizeof(b_grad), NULL);
}

int
main(void)
{
	conv_backprop_test_1();
	conv_backprop_test_2();
	conv_backprop_test_3();
	conv_backprop_test_4();
	puts("OK");
	return 0;
}
