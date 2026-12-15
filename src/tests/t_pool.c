/*
 * Unit tests: pooling layers.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "tensor.h"
#include "layer.h"
#include "mathsubr.h"
#include "utils.h"

#include "helpers.h"

static const fpnum_t TEST_TENSOR[1][3][5][5] = {
	{
		{
			{ 3, 3, 2, 1, 0 },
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
			{  0, 0, 0, 0, 0 },
			{  0, 0, 1, 0, 0 },
			{  9, 0, 0, 7, 0 },
			{  0, 8, 0, 0, 0 },
		},
	},
};

static void
maxpool_test(void)
{
	static const fpnum_t e_k3_s1[1][3][3][3] = {
		{
			{
				{ 3, 3, 3 },
				{ 3, 3, 3 },
				{ 3, 2, 3 },
			},
			{
				{ 2, 3, 4 },
				{ 2, 3, 4 },
				{ 2, 3, 4 },
			},
			{
				{ 1, 1, 2 },
				{ 9, 7, 7 },
				{ 9, 8, 7 },
			},
		},
	};
	static const fpnum_t e_k3_s2[1][3][2][2] = {
		{
			{
				{ 3, 3 },
				{ 3, 3 },
			},
			{
				{ 2, 4 },
				{ 2, 4 },
			},
			{
				{ 1, 2 },
				{ 9, 7 },
			},
		},
	};
	static const fpnum_t e_k3_p1[1][3][5][5] = {
		{
			{
				{ 3, 3, 3, 3, 3 },
				{ 3, 3, 3, 3, 3 },
				{ 3, 3, 3, 3, 3 },
				{ 3, 3, 2, 3, 3 },
				{ 2, 2, 2, 2, 2 },
			},
			{
				{ 1, 2, 3, 4, 4 },
				{ 1, 2, 3, 4, 4 },
				{ 1, 2, 3, 4, 4 },
				{ 1, 2, 3, 4, 4 },
				{ 1, 2, 3, 4, 4 },
			},
			{
				{ 0, 0, 1, 2, 2 },
				{ 0, 1, 1, 2, 2 },
				{ 9, 9, 7, 7, 7 },
				{ 9, 9, 8, 7, 7 },
				{ 9, 9, 8, 7, 7 },
			},
		},
	};
	const layer_spec_t spec_k3_s1 = {
		.type = "max-pool",
		.kernel_size = 3,
		.stride = 1,
	};
	const layer_spec_t spec_k3_s2 = {
		.type = "max-pool",
		.kernel_size = 3,
		.stride = 2,
	};
	const layer_spec_t spec_k3_p1 = {
		.type = "max-pool",
		.kernel_size = 3,
		.stride = 1,
		.padding = 1,
	};
	tensor_t *in;

	in = create_test_tensor(1, 3, 5, 5, VEC(TEST_TENSOR));
	run_layer_test(&spec_k3_s1, in, NULL,
	    VEC(e_k3_s1), sizeof(e_k3_s1), 1, 3, 3, 3);

	in = create_test_tensor(1, 3, 5, 5, VEC(TEST_TENSOR));
	run_layer_test(&spec_k3_s2, in, NULL,
	    VEC(e_k3_s2), sizeof(e_k3_s2), 1, 3, 2, 2);

	in = create_test_tensor(1, 3, 5, 5, VEC(TEST_TENSOR));
	run_layer_test(&spec_k3_p1, in, NULL,
	    VEC(e_k3_p1), sizeof(e_k3_p1), 1, 3, 5, 5);
}

static void
avgpool_test(void)
{
	static const fpnum_t e_k3_s1[1][3][3][3] = {
		{
			{
				{ 1.66666666667, 1.66666666667, 1.66666666667 },
				{ 1.00000000000, 1.22222222222, 1.77777777778 },
				{ 1.11111111111, 0.77777777778, 1.33333333333 },
			},
			{
				{ 1.0, 2.0, 3.0 },
				{ 1.0, 2.0, 3.0 },
				{ 1.0, 2.0, 3.0 },
			},
			{
				{-0.22222222222, 0.11111111111, 0.44444444444 },
				{ 1.11111111111, 0.88888888889, 0.88888888889 },
				{ 2.00000000000, 1.77777777778, 0.88888888889 },
			},
		},
	};
	const layer_spec_t spec_k3_s1 = {
		.type = "avg-pool",
		.kernel_size = 3,
		.stride = 1,
	};
	tensor_t *in = create_test_tensor(1, 3, 5, 5, VEC(TEST_TENSOR));
	run_layer_test(&spec_k3_s1, in, NULL,
	    VEC(e_k3_s1), sizeof(e_k3_s1), 1, 3, 3, 3);
}

static void
maxpool_backprop_test(void)
{
	static const fpnum_t m[3][3] = {
		{ 2,-3, 4 },
		{ 1,-1, 2 },
		{-1, 2, 3 },
	};
	static const fpnum_t l[2][2] = {
		{ 3, -2 },
		{ 1, -1 },
	};
	static const fpnum_t x_grad[3][3] = {
		{ 3, 0,-2 },
		{ 0, 0, 0 },
		{ 0, 1,-1 },
	};
	const layer_spec_t spec = {
		.type = "max-pool",
		.filters = 1,
		.kernel_size = 2,
		.stride = 1,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(1, 1, 3, 3, VEC(m));
	tensor_t *loss = create_test_tensor(1, 1, 2, 2, VEC(l));
	run_layer_backprop_test(&spec, in, NULL, loss,
	    VEC(x_grad), sizeof(x_grad), NULL);
}

static void
avgpool_backprop_test(void)
{
	static const fpnum_t m[3][3] = {
		{ 2,-3, 4 },
		{ 1,-1, 2 },
		{-1, 2, 3 },
	};
	static const fpnum_t l[2][2] = {
		{ 3, -2 },
		{ 1, -1 },
	};
	static const fpnum_t x_grad[3][3] = {
		{ 0.75,  0.25, -0.50 },
		{ 1.00,  0.25, -0.75 },
		{ 0.25,  0.00, -0.25 },
	};
	const layer_spec_t spec = {
		.type = "avg-pool",
		.filters = 1,
		.kernel_size = 2,
		.stride = 1,
		.padding = 0,
	};
	tensor_t *in = create_test_tensor(1, 1, 3, 3, VEC(m));
	tensor_t *loss = create_test_tensor(1, 1, 2, 2, VEC(l));
	run_layer_backprop_test(&spec, in, NULL, loss,
	    VEC(x_grad), sizeof(x_grad), NULL);
}

/*
 * Max-pool with padding on all-negative input: the padding elements
 * must be ignored (i.e. treated as -inf rather than zero).
 */
static void
maxpool_neg_pad_test(void)
{
	static const fpnum_t m[3][3] = {
		{ -1, -2, -3 },
		{ -4, -5, -6 },
		{ -7, -8, -9 },
	};
	static const fpnum_t e[4][4] = {
		{ -1, -1, -2, -3 },
		{ -1, -1, -2, -3 },
		{ -4, -4, -5, -6 },
		{ -7, -7, -8, -9 },
	};
	static const fpnum_t l[4][4] = {
		{  1,  2,  3,  4 },
		{  5,  6,  7,  8 },
		{  9, 10, 11, 12 },
		{ 13, 14, 15, 16 },
	};
	static const fpnum_t x_grad[3][3] = {
		{ 14, 10, 12 },
		{ 19, 11, 12 },
		{ 27, 15, 16 },
	};
	const layer_spec_t spec = {
		.type = "max-pool",
		.kernel_size = 2,
		.stride = 1,
		.padding = 1,
	};
	tensor_t *in, *loss;

	in = create_test_tensor(1, 1, 3, 3, VEC(m));
	run_layer_test(&spec, in, NULL, VEC(e), sizeof(e), 1, 1, 4, 4);

	in = create_test_tensor(1, 1, 3, 3, VEC(m));
	loss = create_test_tensor(1, 1, 4, 4, VEC(l));
	run_layer_backprop_test(&spec, in, NULL, loss,
	    VEC(x_grad), sizeof(x_grad), NULL);
}

int
main(void)
{
	maxpool_test();
	avgpool_test();
	maxpool_backprop_test();
	avgpool_backprop_test();
	maxpool_neg_pad_test();
	puts("OK");
	return 0;
}
