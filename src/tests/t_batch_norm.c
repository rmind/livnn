/*
 * Unit tests: batch normalization.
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

static const fpnum_t TEST_TENSOR[3][3][2][2] = {
	{
		{
			{ 2,-5 },
			{ 3, 3 },
		},
		{
			{ 1, 1 },
			{ 1, 1 },
		},
		{
			{ 1, 2 },
			{ 5, 7 },
		},
	},
	{
		{
			{ 1, 2 },
			{ 3, 4 },
		},
		{
			{ 5, 6 },
			{-1, 1 },
		},
		{
			{ 3, 2 },
			{ 5, 1 },
		},
	},
	{
		{
			{ 2, 2 },
			{ 2, 2 },
		},
		{
			{ 2, 3 },
			{ 4, 5 },
		},
		{
			{-3, 1 },
			{ 3, 1 },
		},
	},
};

static void
batch_norm_test(void)
{
	static const fpnum_t e[3][3][2][2] = {
		{
			{
				{ 0.115457, -3.117358 },
				{ 0.577288,  0.577288 },
			},
			{
				{-0.687665, -0.687665 },
				{-0.687665, -0.687665 },
			},
			{
				{-0.541783, -0.135445 },
				{ 1.083567,  1.896242 },
			},
		},
		{
			{
				{-0.346373,  0.115457 },
				{ 0.577288,  1.039119 },
			},
			{
				{ 1.253977,  1.739388 },
				{-1.658486, -0.687665 },
			},
			{
				{ 0.270891, -0.135445 },
				{ 1.083567, -0.541783 },
			},
		},
		{
			{
				{ 0.115457,  0.115457 },
				{ 0.115457,  0.115457 },
			},
			{
				{-0.202254,  0.283156 },
				{ 0.768567,  1.253977 },
			},
			{
				{-2.167134, -0.541783 },
				{ 0.270891, -0.541783 },
			},
		},
	};
	static const fpnum_t g[3] = { 1, 1, 1 };  // gamma
	static const fpnum_t b[3] = { 0, 0, 0 };  // beta
	static const fpnum_t a[3 * 2] = {
		0, 0, 0, 1, 1, 1
	};
	const layer_spec_t spec = {
		.type = "batch-norm",
		.epsilon = 0.001,
		.force_stats_calc = true,
	};
	tensor_t *in = create_test_tensor(3, 3, 2, 2, VEC(TEST_TENSOR));
	weights_t *w = create_weights_aux(VEC(g), sizeof(g),
	    VEC(b), sizeof(b), VEC(a), sizeof(a));
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 3, 3, 2, 2);
}

static void
batch_norm_runavg_test(void)
{
	static const fpnum_t e[3][3][2][2] = {
		{
			{
				{ 1.271521, -8.618089 },
				{ 2.684322,  2.684322 },
			},
			{
				{ 2.837823,  2.837823 },
				{ 2.837823,  2.837823 },
			},
			{
				{-0.316052,  0.737455 },
				{ 3.897977,  6.004992 },
			},
		},
		{
			{
				{-0.141280,  1.271521 },
				{ 2.684322,  4.097124 },
			},
			{
				{ 7.997503,  9.287424 },
				{ 0.257984,  2.837823 },
			},
			{
				{ 1.790962,  0.737455 },
				{ 3.897977, -0.316052 },
			},
		},
		{
			{
				{ 1.271521,  1.271521 },
				{ 1.271521,  1.271521 },
			},
			{
				{ 4.127743,  5.417664 },
				{ 6.707583,  7.997503 },
			},
			{
				{-4.530082, -0.316052 },
				{ 1.790962, -0.316052 },
			},
		},
	};
	static const fpnum_t g[3] = { 1, 1, 1 };  // gamma
	static const fpnum_t b[3] = { 0, 0, 0 };  // beta
	static const fpnum_t a[3 * 2] = {
		1.1, -1.2, 1.3,  // mean
		0.5, 0.6, 0.9,  // variance
	};
	const layer_spec_t spec = {
		.type = "batch-norm",
		.epsilon = 0.001,
	};
	tensor_t *in = create_test_tensor(3, 3, 2, 2, VEC(TEST_TENSOR));
	weights_t *w = create_weights_aux(VEC(g), sizeof(g),
	    VEC(b), sizeof(b), VEC(a), sizeof(a));
	run_layer_test(&spec, in, w, VEC(e), sizeof(e), 3, 3, 2, 2);
}

static void
batch_norm_backprop_test(void)
{
	static const fpnum_t l[3][3][2][2] = {
		{
			{
				{ 0.1, 0.5 },
				{ 0.5, 0.3 },
			},
			{
				{ 0.3, 0.5 },
				{ 0.3, 0.5 },
			},
			{
				{ 0.5, 0.1 },
				{ 0.5, 0.1 },
			},
		},
		{
			{
				{ 0.2, 0.3 },
				{ 0.3, 0.5 },
			},
			{
				{ 0.5, 0.3 },
				{ 0.3, 0.2 },
			},
			{
				{ 0.1, 0.1 },
				{ 0.1, 0.1 },
			},
		},
		{
			{
				{ 0.1, 0.2 },
				{ 0.3, 0.4 },
			},
			{
				{ 0.5, 0.6 },
				{ 0.7, 0.8 },
			},
			{
				{ 0.1, 0.1 },
				{ 0.1, 0.1 },
			},
		},
	};
	static const fpnum_t g[3] = { 1, 1, 1 };  // gamma
	static const fpnum_t b[3] = { 0, 0, 0 };  // beta
	static const fpnum_t a[3 * 2] = { 0, 0, 0, 1, 1, 1 };  // auxiliary
	static const fpnum_t x_grad[3][3][2][2] = {
		{
			{
				{-0.094829582,  0.051117271 },
				{ 0.095443584,  0.003077398 },
			},
			{
				{-0.048388906,  0.048693251 },
				{-0.048388906,  0.048693251 },
			},
			{
				{ 0.139421642, -0.026095251 },
				{ 0.127494425, -0.041004270 },
			},
		},
		{
			{
				{-0.054187279, -0.002463390 },
				{ 0.003077398,  0.100984372 },
			},
			{
				{-0.031686425, -0.148863509 },
				{-0.008199068, -0.096929982 },
			},
			{
				{-0.029077055, -0.026095251 },
				{-0.035040662, -0.023113444 },
			},
		},
		{
			{
				{-0.094829582, -0.048646491 },
				{-0.002463390,  0.043719701 },
			},
			{
				{ 0.028598331,  0.057044502 },
				{ 0.085490644,  0.113936819 },
			},
			{
				{-0.011186228, -0.023113444 },
				{-0.029077055, -0.023113444 },
			},
		},
	};
	static const fpnum_t g_grad[3] = {
		-0.3117358,
		 1.0234075,
		 0.2167135,
	};
	static const fpnum_t b_grad[3] = {
		3.70000004,
		5.50000000,
		2.00000000,
	};
	static const fpnum_t mov_avg[3 * 2] = {
		0.17499999, 0.24166667, 0.23333333,  // mean
		1.41136360, 1.36287879, 1.56060600,  // variance
	};
	const layer_spec_t spec = {
		.type = "batch-norm",
		.decay = 0.1,
		.epsilon = 0.001,
	};
	tensor_t *in = create_test_tensor(3, 3, 2, 2, VEC(TEST_TENSOR));
	weights_t *w = create_weights_aux(VEC(g), sizeof(g),
	    VEC(b), sizeof(b), VEC(a), sizeof(a));
	tensor_t *loss = create_test_tensor(3, 3, 2, 2, VEC(l));
	run_layer_backprop_test(&spec, in, w, loss,
	    VEC(x_grad), sizeof(x_grad), g_grad, sizeof(g_grad),
	    b_grad, sizeof(b_grad), mov_avg, sizeof(mov_avg), NULL);
}

int
main(void)
{
	batch_norm_test();
	batch_norm_runavg_test();
	batch_norm_backprop_test();
	puts("OK");
	return 0;
}
