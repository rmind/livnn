/*
 * Unit tests: NN XOR test.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>
#include <math.h>

#define	_NN_PRIVATE
#include "nn_impl.h"
#include "dataset.h"
#include "utils.h"

#include "helpers.h"

static const tensor_dims_t X_DIMS = {
	.nchan = 1, .height = 1, .width = 2
};

static const fpnum_t X[4][2] = {
	{ 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 },
};

static const fpnum_t T[4][1] = {
	{ 0 }, { 1 }, { 1 }, { 0 },
};

static void
verify_test_nn(nn_t *nn, const tensor_dims_t *dims,
    size_t nitems, const fpnum_t *v, const fpnum_t *targets,
    unsigned out_layer_idx)
{
	for (unsigned i = 0; i < nitems; i++) {
		tensor_t *in, *result;
		layer_t *l_in, *l_out;
		fpnum_t result_val;
		int ret;

		in = tensor_create(1, dims);
		tensor_copyin(in, v + (i * tensor_get_ivolume(in)));

		ret = nn_adj_batchsize(nn, in);
		TASSERT(ret == 0);

		l_in = nn_lookup_layer(nn, 0);
		ret = nn_feed_forward(nn, l_in, in);
		TASSERT(ret == 0);

		l_out = nn_lookup_layer(nn, out_layer_idx);
		result = layer_get_output(l_out);
		ASSERT(result);

		TASSERT(tensor_get_size(result) == 1);
		tensor_copyout(result, &result_val);

		/*
		 * Verify that the result matches the target.
		 * Allow up to 1% error margin.
		 */
		if ((unsigned)targets[i] == 1) {
			ASSERT(result_val > 0.99);
		} else {
			ASSERT(result_val < 0.01);
		}

		tensor_destroy(in);
	}
}

static void
nn_xor_test(void)
{
	static const weight_init_t ws = {
		.param_init = WI_GLOROT_UNIFORM,
	};
	static const layer_spec_t layer_spec[] = {
		{
			.type = "linear",
			.outputs = 3,
			.weight_init = &ws,
		},
		{
			.type = "activation",
			.activation = FUNC_SIGMOID,
		},
		{
			.type = "linear",
			.outputs = 1,
			.weight_init = &ws,
		},
		{
			.type = "activation",
			.activation = FUNC_SIGMOID,
		},
		{
			.type = "loss",
			.loss = L_BINARY_CROSS_ENTROPY,
		},
	};
	static const nn_spec_t xor_spec = {
		.input = {
			.width = 2,
			.height = 1,
			.channels = 1,
		},
		.training = {
			.batch_size = 1,
			.epochs = 10000,
			.optimizer = {
				.algo = OPTIM_SGD,
				.learning_rate = 0.1,
			}
		},
		.layers = layer_spec,
		.nlayers = __arraycount(layer_spec),
		.flags = NN_SEQUENTIAL,
	};
	static const unsigned loss_layer_idx = 4;
	nn_t *nn;
	dataset_t *ds;

	ds = get_test_dataset(1, &X_DIMS, VEC(X), __arraycount(X), VEC(T), 1);
	nn = train_test_nn(&xor_spec, ds);

	verify_test_nn(nn, &X_DIMS, __arraycount(X), VEC(X), VEC(T), loss_layer_idx);

	nn_destroy(nn);
	dataset_destroy(ds);
}

int
main(void)
{
	nn_xor_test();
	puts("OK");
	return 0;
}
