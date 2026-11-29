/*
 * Unit tests: L2 regularization.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>

#include "nn.h"
#include "dataset.h"
#include "utils.h"

#include "helpers.h"

static const tensor_dims_t X_DIMS = {
	.nchan = 1, .height = 1, .width = 3
};
static const fpnum_t X[1][3] = {
	{ -0.2, 0.0, 0.3 },
};
static const fpnum_t T[1][2] = {
	{ 0.5, 1.5 },
};

static void
verify_l2_reg(nn_t *nn)
{
	static const fpnum_t out[] = {
		1.0624890, 2.0911200,
	};
	static const fpnum_t e_w[] = {
		0.1020639, 0.1996002, 0.2960045,
		0.4015814, 0.4990005, 0.5952290,
	};
	static const fpnum_t e_b[] = {
		0.9866818, 1.9840967,
	};
	layer_t *l;
	weights_param_t w, b;

	l = nn_lookup_layer(nn, 0);
	TASSERT(l);

	// Verify the output tensor
	TASSERT(validate_tensor(l->output, 1, 1, 2, 1, out, sizeof(out)));
	TASSERT(l->local_grads);

	// Verify the updated weights.
	w = weights_get(l->weights, W_PARAM_0);
	TASSERT(validate_vec_eq(&w.values, e_w, w.size));

	b = weights_get(l->weights, W_PARAM_1);
	TASSERT(validate_vec_eq(&b.values, e_b, b.size));

	// Verify the loss
	TASSERT(fpnum_nearly_eq(nn->training_ctx.loss, 0.332908));
}

static void
l2_reg_test(void)
{
	static const weight_init_t ws = {
		.param_init_func = init_test_weights,
	};
	static const layer_spec_t layer_spec[] = {
		{
			.type = "linear",
			.outputs = 2,
			.weight_init = &ws,
		},
		{
			.type = "loss",
			.loss = L_MEAN_SQUARED_ERROR,
		},
	};
	static const nn_spec_t spec = {
		.input = {
			.width = 3,
			.height = 1,
			.channels = 1,
		},
		.training = {
			.batch_size = 1,
			.epochs = 2,
			.optimizer = {
				.algo = OPTIM_SGD,
				.learning_rate = 0.01,
				.l2_reg_strength = 0.1,
			},
		},
		.layers = layer_spec,
		.nlayers = __arraycount(layer_spec),
		.flags = NN_SEQUENTIAL,
	};
	nn_t *nn;
	dataset_t *ds;

	ds = get_test_dataset(1, &X_DIMS, VEC(X), __arraycount(X), VEC(T), 2);

	nn = train_test_nn(&spec, ds);
	verify_l2_reg(nn);

	nn_destroy(nn);
	dataset_destroy(ds);
}

int
main(void)
{
	l2_reg_test();
	puts("OK");
	return 0;
}
