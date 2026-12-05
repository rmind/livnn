/*
 * Unit tests: batch normalization.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define	_NN_PRIVATE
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
batch_norm_backprop_test_1(void)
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

static void
batch_norm_backprop_test_2(void)
{
	static const fpnum_t x[] = { 1, 3, 5, 7 };
	static const fpnum_t l[] = { 0.2, -0.3, 0.4, 0.1 };
	// Use different gamma and beta values:
	static const fpnum_t g[] = { 2 };  // gamma
	static const fpnum_t b[] = { 0.5 };  // beta
	static const fpnum_t a[] = { 0, 1 };
	static const fpnum_t x_grad[] = {
		0.088888889, -0.259259259, 0.192592593, -0.022222222,
	};
	static const fpnum_t g_grad[] = { 0.133333333 };
	static const fpnum_t b_grad[] = { 0.4 };
	const layer_spec_t spec = {
		.type = "batch-norm",
		.decay = 0.1,
		.epsilon = 4,
	};
	tensor_t *in = create_test_tensor(4, 1, 1, 1, VEC(x));
	weights_t *w = create_weights_aux(VEC(g), sizeof(g),
	    VEC(b), sizeof(b), VEC(a), sizeof(a));
	tensor_t *loss = create_test_tensor(4, 1, 1, 1, VEC(l));
	run_layer_backprop_test(&spec, in, w, loss,
	    VEC(x_grad), sizeof(x_grad), g_grad, sizeof(g_grad),
	    b_grad, sizeof(b_grad), NULL);
}

static void
batch_norm_backprop_test_3(void)
{
	static const tensor_dims_t X_DIMS = {
		.nchan = 2, .height = 1, .width = 1,
	};
	static const fpnum_t X[4][2] = {
		{ 1, 98 }, { 3, 98 }, { 5, 98 }, { 7, 106 },
	};
	static const fpnum_t TARGETS[4][2] = {
		{ -0.5, -0.5 }, { -0.5, -0.5 }, { -0.5, -0.5 }, { -0.5, -0.5 },
	};
	static const layer_spec_t layer_spec[] = {
		{
			.type = "batch-norm",
			.epsilon = 4,
		},
		{
			.type = "loss",
			.loss = L_MEAN_SQUARED_ERROR,
		},
	};
	static const nn_spec_t spec = {
		.input = {
			.width = 1,
			.height = 1,
			.channels = 2,
		},
		.training = {
			.batch_size = 4,
			.epochs = 2,
			.optimizer = {
				.algo = OPTIM_SGD,
				.learning_rate = 0.1,
			},
		},
		.layers = layer_spec,
		.nlayers = __arraycount(layer_spec),
		.flags = NN_SEQUENTIAL,
	};
	// Outputs after 2 epochs:
	static const fpnum_t out[4][2] = {
		{ -0.994444, -0.5125 }, { -0.364815, -0.5125 },
		{  0.264815, -0.5125 }, {  0.894444,  1.3375 },
	};
	static const fpnum_t g_grad[] = { 0.524691, 0.69375 };
	static const fpnum_t b_grad[] = { 0.45, 0.45 };
	static const fpnum_t x_grad[4][2] = {
		{ -0.033036, -0.006685 }, { -0.011012, -0.006685 },
		{  0.011012, -0.006685 }, {  0.033036,  0.020054 },
	};
	static const fpnum_t expected_gamma[] = { 0.891975, 0.855625 };
	static const fpnum_t expected_beta[] = { -0.095, -0.095 };
	nn_t *nn;
	dataset_t *ds;
	layer_t *l;
	tensor_t *dx;
	weights_param_t w;

	ds = get_test_dataset(4, &X_DIMS, VEC(X),
	    __arraycount(X), VEC(TARGETS), 2);
	nn = train_test_nn(&spec, ds);

	l = nn_lookup_layer(nn, 0);
	TASSERT(l && l->local_grads && l->weights);

	// Feed-forward output
	TASSERT(validate_tensor(l->output, 4, 2, 1, 1, VEC(out), sizeof(out)));

	// Local gradients
	w = weights_get(l->local_grads, W_PARAM_0);  // dgamma
	TASSERT(w.size == __arraycount(g_grad));
	TASSERT(validate_vec_eq(&w.values, g_grad, w.size));

	w = weights_get(l->local_grads, W_PARAM_1);  // dbeta
	TASSERT(w.size == __arraycount(b_grad));
	TASSERT(validate_vec_eq(&w.values, b_grad, w.size));

	dx = layer_get_gradient(l, 0);
	TASSERT(validate_tensor(dx, 4, 2, 1, 1, VEC(x_grad), sizeof(x_grad)));

	// Updated weights
	w = weights_get(l->weights, W_PARAM_0);  // gamma
	TASSERT(w.size == __arraycount(expected_gamma));
	TASSERT(validate_vec_eq(&w.values, expected_gamma, w.size));

	w = weights_get(l->weights, W_PARAM_1);  // beta
	TASSERT(w.size == __arraycount(expected_beta));
	TASSERT(validate_vec_eq(&w.values, expected_beta, w.size));

	nn_destroy(nn);
	dataset_destroy(ds);
}

int
main(void)
{
	batch_norm_test();
	batch_norm_runavg_test();
	batch_norm_backprop_test_1();
	batch_norm_backprop_test_2();
	batch_norm_backprop_test_3();
	puts("OK");
	return 0;
}
