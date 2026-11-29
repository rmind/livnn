/*
 * Unit tests: loss functions.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>

#include "nn.h"
#include "mathsubr.h"
#include "utils.h"

#include "helpers.h"

static const struct test_case {
	lossfunc_id_t	id;
	unsigned	len;
	const fpnum_t *	x;	// logits or predictions/probabilities
	const fpnum_t *	e;	// expected output (if relevant)
	const fpnum_t *	t;	// targets
	const fpnum_t *	g;	// expected gradient
	fpnum_t		loss;
} TEST_CASES[] = {
	{
		.id = L_MEAN_SQUARED_ERROR,
		.len = 2,
		.x = (const fpnum_t []){ 1, 1 },
		.t = (const fpnum_t []){ 1, 0 },
		.g = (const fpnum_t []){ 0, 1 },
		.loss = 0.5
	},
	{
		.id = L_MEAN_SQUARED_ERROR,
		.len = 2,
		.x = (const fpnum_t []){ -0.2,  7.9 },
		.t = (const fpnum_t []){  1.3,  3.2 },
		.g = (const fpnum_t []){ -1.5,  4.7 },
		.loss = 12.17,
	},
	{
		.id = L_BINARY_CROSS_ENTROPY,
		.len = 4,
		.x = (const fpnum_t []){ 0.7, 0.5, 0.8, 0.1 },
		.t = (const fpnum_t []){   1,   0,   1,   0 },
		.g = (const fpnum_t []){
			-0.3571428, 0.5000000, -0.3125000, 0.2777777,
		},
		.loss = 0.34458154,
	},

	// Numeric stability checks (e.g. log(0) cases).
	{
		.id = L_BINARY_CROSS_ENTROPY,
		.len = 1,
		.x = (const fpnum_t []){ 0 },
		.t = (const fpnum_t []){ 1 },
		.g = (const fpnum_t []){ -10000000 },
		.loss = 16.118095,  // XXX
	},
};

static void
test_loss_funcs(void)
{
	for (unsigned i = 0; i < __arraycount(TEST_CASES); i++) {
		const struct test_case *t = &TEST_CASES[i];
		const layer_spec_t spec = {
			.type = "loss",
			.loss = t->id,
		};
		tensor_t *in = create_test_tensor(1, 1, 1, t->len, t->x);
		run_loss_test(&spec, in, t->e, t->t, t->g, t->len, t->loss);
	}
}

static void
sigmoid_bce_loss_test(void)
{
	static const fpnum_t x[] = {
		-2.0, 1.0, 0.0,-1.5, 3.0
	};
	static const fpnum_t result[] = {
		0.1192029, 0.7310586, 0.5000000, 0.1824255, 0.9525741
	};
	static const fpnum_t targets[] = {
		0.0, 0.0, 1.0, 1.0, 1.0
	};
	static const fpnum_t grad[] = {
		0.0238405, 0.1462117,-0.1000000,-0.1635148,-0.0094851
	};
	static const fpnum_t loss = 0.7766675;
	const layer_spec_t spec = {
		.type = "sigmoid-bce-loss",
	};
	tensor_t *in = create_test_tensor(1, 1, 1, 5, x);
	run_loss_test(&spec, in, result, targets, grad, __arraycount(x), loss);
}

int
main(void)
{
	test_loss_funcs();
	sigmoid_bce_loss_test();
	puts("OK");
	return 0;
}
