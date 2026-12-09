/*
 * Unit tests: basic training test.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>

#include <stdio.h>
#include <string.h>

#define	_NN_PRIVATE
#include "nn_impl.h"
#include "dataset.h"
#include "utils.h"

#include "helpers.h"

static void
verify_test_1(nn_t *nn)
{
	static const fpnum_t out[] = {
		2.4000000954, 5.1999998093
	};
	static const fpnum_t dw[] = {
		1.9000000954, 3.8000001907, 5.7000002861,
		3.6999998093, 7.3999996185, 11.0999994278,
	};
	static const fpnum_t db[] = {
		1.9000000954, 3.6999998093,
	};
	static const fpnum_t uw[] = {
		0.0810000002, 0.1620000005, 0.2430000156,
		0.3630000055, 0.4259999990, 0.4890000224,
	};
	static const fpnum_t ub[] = {
		0.9810000062, 1.9630000591
	};
	layer_t *l;
	weights_param_t w, b;

	l = nn_lookup_layer(nn, 0);
	TASSERT(l);

	// Verify the output tensor
	TASSERT(validate_tensor(l->output, 1, 1, 2, 1, out, sizeof(out)));
	TASSERT(l->local_grads);

	// Verify local gradients.
	w = weights_get(l->local_grads, W_PARAM_0);
	TASSERT(w.size == __arraycount(dw));
	TASSERT(validate_vec_eq(&w.values, dw, w.size));

	b = weights_get(l->local_grads, W_PARAM_1);
	TASSERT(b.size == __arraycount(db));
	TASSERT(validate_vec_eq(&b.values, db, b.size));

	// Verify the updated weights.
	w = weights_get(l->weights, W_PARAM_0);
	TASSERT(w.size == __arraycount(uw));
	TASSERT(validate_vec_eq(&w.values, uw, w.size));

	b = weights_get(l->weights, W_PARAM_1);
	TASSERT(b.size == __arraycount(ub));
	TASSERT(validate_vec_eq(&b.values, ub, b.size));

	// Verify the loss
	TASSERT(fpnum_nearly_eq(nn->training_ctx.loss, 8.650000));
}

/*
 * nn_test_1: Single batch, single layer, one epoch; verify that the output
 * vector, gradients and the weight update are mathematically correct.
 */
static void
nn_test_1(void)
{
	static const tensor_dims_t X_DIMS = {
		.nchan = 1, .height = 1, .width = 3
	};
	static const fpnum_t X[1][3] = {
		{ 1.0, 2.0, 3.0 },
	};
	static const fpnum_t TARGETS[1][2] = {
		{ 0.5, 1.5 },
	};
	static const weight_init_t ws = {
		.param_init_func = init_test_weights,
	};
	static const layer_spec_t layer_spec[] = {
		{
			.type = "linear",
			.input = &X_DIMS,
			.outputs = 2,
			.weight_init = &ws,
		},
		{
			.type = "loss",
			.loss = L_MEAN_SQUARED_ERROR,
		},
	};
	static const optim_spec_t optim_spec = {
		.algo = OPTIM_SGD,
	};
	static const nn_spec_t spec1 = {
		.batch_size = 1,
		.epochs = 1,
		.optimizer = &optim_spec,
		.layers = layer_spec,
		.nlayers = __arraycount(layer_spec),
		.flags = NN_SEQUENTIAL,
	};
	nn_t *nn;
	dataset_t *ds;

	ds = get_test_dataset(1, &X_DIMS, VEC(X),
	    __arraycount(X), VEC(TARGETS), 2);
	nn = train_test_nn(&spec1, ds);

	verify_test_1(nn);

	nn_destroy(nn);
	dataset_destroy(ds);
}

static void
verify_test_2(nn_t *nn)
{
	static const fpnum_t out[] = {
		0.7897219, 0.9542406,
		0.6609855, 0.7231360,
	};
	static const fpnum_t dw[] = {
		-0.2737450, 0.1955321, -0.1173192,
		0.0405867, -0.0289905, 0.0173943,
	};
	static const fpnum_t db[] = {
		0.1595366, 0.0562703,
	};
	static const fpnum_t uw[] = {
		0.1063533, 0.1943085, 0.3050295,
		0.3985092, 0.5019455, 0.5975998,
	};
	static const fpnum_t ub[] = {
		0.9938741, 1.9982329
	};
	layer_t *l;
	weights_param_t w, b;

	l = nn_lookup_layer(nn, 1);
	TASSERT(l);

	// Verify the output tensor
	TASSERT(validate_tensor(l->output, 2, 1, 2, 1, out, sizeof(out)));

	// Verify local gradients.
	l = nn_lookup_layer(nn, 0);
	TASSERT(l->local_grads);

	w = weights_get(l->local_grads, W_PARAM_0);
	TASSERT(w.size == __arraycount(dw));
	TASSERT(validate_vec_eq(&w.values, dw, w.size));

	b = weights_get(l->local_grads, W_PARAM_1);
	TASSERT(b.size == __arraycount(db));
	TASSERT(validate_vec_eq(&b.values, db, b.size));

	// Verify the updated weights.
	w = weights_get(l->weights, W_PARAM_0);
	TASSERT(w.size == __arraycount(uw));
	TASSERT(validate_vec_eq(&w.values, uw, w.size));

	b = weights_get(l->weights, W_PARAM_1);
	TASSERT(b.size == __arraycount(ub));
	TASSERT(validate_vec_eq(&b.values, ub, b.size));

	// Verify the loss
	TASSERT(fpnum_nearly_eq(nn->training_ctx.loss, 0.957742));
}

/*
 * nn_test: 2 batches, 2 layers and 2 epochs; verify that the 1) gradients
 * propagate as expected; 2) batches are handled correctly.
 */
static void
nn_test_2(void)
{
	static const tensor_dims_t X_DIMS = {
		.nchan = 1, .height = 1, .width = 3
	};
	static const fpnum_t X[4][3] = {
		{ 1.0,-2.0, 3.0 },
		{-1.0, 2.0,-3.0 },
		{ 3.5,-2.5, 1.5 },
		{-3.5, 2.5,-1.5 },
	};
	static const fpnum_t TARGETS[4][2] = {
		{ 0.1,-0.8 },
		{-0.2, 0.7 },
		{ 0.3,-0.6 },
		{-0.4, 0.5 }
	};
	static const weight_init_t ws = {
		.param_init_func = init_test_weights,
	};
	static const layer_spec_t layer_spec[] = {
		{
			.type = "linear",
			.input = &X_DIMS,
			.outputs = 2,
			.weight_init = &ws,
		},
		{
			.type = "activation",
			.activation = FUNC_SIGMOID,
		},
		{
			.type = "loss",
			.loss = L_MEAN_SQUARED_ERROR,
		},
	};
	static const optim_spec_t optim_spec = {
		.algo = OPTIM_SGD,
	};
	static const nn_spec_t spec1 = {
		.batch_size = 2,
		.epochs = 2,
		.optimizer = &optim_spec,
		.layers = layer_spec,
		.nlayers = __arraycount(layer_spec),
		.flags = NN_SEQUENTIAL,
	};
	nn_t *nn;
	dataset_t *ds;

	ds = get_test_dataset(2, &X_DIMS, VEC(X),
	    __arraycount(X), VEC(TARGETS), 2);
	nn = train_test_nn(&spec1, ds);

	verify_test_2(nn);

	nn_destroy(nn);
	dataset_destroy(ds);
}

static void
nn_no_optimizer_test(void)
{
	static const tensor_dims_t X_DIMS = {
		.nchan = 1, .height = 1, .width = 3
	};
	static const layer_spec_t layer_spec[] = {
		{
			.type = "linear",
			.input = &X_DIMS,
			.outputs = 2,
		},
	};
	static const nn_spec_t spec = {
		.batch_size = 1,
		.layers = layer_spec,
		.nlayers = __arraycount(layer_spec),
	};
	nn_t *nn;
	int ret;

	// Inference does not need the optimizer.
	nn = nn_create(&spec);
	TASSERT(nn);
	ret = nn_init(nn, false);
	TASSERT(ret == 0);
	nn_destroy(nn);

	// Training must fail without the optimizer.
	nn = nn_create(&spec);
	TASSERT(nn);
	ret = nn_init(nn, true);
	TASSERT(ret == -1);
	TASSERT(nn_get_error(nn, NULL) == NN_ERR_INVALID);
	nn_destroy(nn);
}

int
main(void)
{
	nn_test_1();
	nn_test_2();
	nn_no_optimizer_test();
	puts("OK");
	return 0;
}
