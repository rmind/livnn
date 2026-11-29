/*
 * Unit tests: activation functions.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>

#include "nn.h"
#include "mathsubr.h"
#include "utils.h"

#include "helpers.h"

static const fpnum_t X[] = {
	-0.3, 0.7, 0.2, 0.0, 1.0
};

static const fpnum_t L[] = {
	-0.1, 0.5, 0.3, -0.4, 0.2,
};

static const struct test_case {
	activation_id_t	id;
	const fpnum_t	y[__arraycount(X)];
	const fpnum_t	g[__arraycount(X)];
} TEST_CASES[] = {
	{
		.id = FUNC_SIGMOID,
		.y = { 0.4255574, 0.6681877, 0.5498340, 0.5000000, 0.7310585 },
		.g = {-0.0244458, 0.1108564, 0.0742549,-0.1000000, 0.0393223 },
	},
	{
		.id = FUNC_TANH,
		.y = {-0.2913126, 0.6043677, 0.1973753, 0.0000000, 0.7615941 },
		.g = {-0.0915136, 0.3173698, 0.2883129,-0.4000000, 0.0839948 },
	},
	{
		.id = FUNC_RELU,
		.y = { 0.0000000, 0.7000000, 0.2000000, 0.0000000, 1.0000000 },
		.g = { 0.0000000, 0.5000000, 0.3000000, 0.0000000, 0.2000000 },
	},
	{
		.id = FUNC_LEAKY_RELU,
		.y = {-0.0030000, 0.7000000, 0.2000000, 0.0000000, 1.0000000 },
		.g = {-0.0010000, 0.5000000, 0.3000000,-0.0040000, 0.2000000 },
	},
	{
		.id = FUNC_SELU,
		.y = {-0.4556660, 0.7354899, 0.2101400, 0.0000000, 1.0506999 },
		.g = {-0.1302428, 0.5253499, 0.3152099,-0.7032377, 0.2101399 },
	},
	{
		.id = FUNC_SILU,
		.y = {-0.1276672, 0.4677314, 0.1099668, 0.0000000, 0.7310585 },
		.g = {-0.0352219, 0.4116933, 0.1798011,-0.2000000, 0.1855341 },
	},

};

static void
test_loss_funcs(void)
{
	for (unsigned i = 0; i < __arraycount(TEST_CASES); i++) {
		const struct test_case *t = &TEST_CASES[i];
		const layer_spec_t spec = {
			.type = "activation",
			.activation = t->id,
		};
		tensor_t *in, *loss;

		in = create_test_tensor(1, 1, 1, __arraycount(X), VEC(X));
		run_layer_test(&spec, in, NULL, VEC(t->y), sizeof(t->y),
		    1, 1, 1, __arraycount(t->y));

		in = create_test_tensor(1, 1, 1, __arraycount(X), VEC(X));
		loss = create_test_tensor(1, 1, 1, __arraycount(L), VEC(L));
		run_layer_backprop_test(&spec, in, NULL, loss,
		    VEC(t->g), sizeof(t->g), NULL);
	}
}

int
main(void)
{
	test_loss_funcs();
	puts("OK");
	return 0;
}
