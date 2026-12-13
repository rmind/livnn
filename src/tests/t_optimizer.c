/*
 * Unit tests: optimizer.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn_impl.h"
#include "mathsubr.h"
#include "utils.h"

#include "helpers.h"

static void
test_sgd(void)
{
	static const optim_spec_t spec = {
		.algo = OPTIM_SGD,
		.learning_rate = 0.01,
	};
	static const fpnum_t W0[] =	{ 0.1, 0.2 };
	static const fpnum_t W2[] =	{ 0.3, 0.4 };
	static const fpnum_t DW[] =	{ 1.4, 1.3 };
	static const fpnum_t W0_UP[] =	{ 0.0860000029, 0.187000006 };
	const weights_spec_t ws = {
		.sizes = {
			[W_PARAM_0] = 2,
			// Let W_PARAM_1 be unused
			[W_PARAM_2] = 2,
		},
		.flags = {
			[W_PARAM_2] = WP_NO_UPDATE,
		},
	};
	weights_t *w = weights_create(0, &ws);
	weights_t *dw =
	    create_weights_aux(DW, sizeof(DW), NULL, 0, DW, sizeof(DW));
	vpu_addr_t v0, v2;
	optimizer_t *ctx;
	int ret;

	v0 = weights_get_values(w, W_PARAM_0);
	vpu_mem_copyin(W0, &v0, sizeof(W0));

	TASSERT(weights_get(w, W_PARAM_1).size == 0);

	v2 = weights_get_values(w, W_PARAM_2);
	vpu_mem_copyin(W2, &v2, sizeof(W2));

	ctx = optimizer_create(&spec);
	TASSERT(ctx);

	ret = optimizer_wstate_init(ctx, w);
	TASSERT(ret == 0);

	optimizer_update(ctx, dw, w);
	TASSERT(vpu_sync() == 0);
	TASSERT(validate_vec_eq(&v0, W0_UP, __arraycount(W0_UP)));

	// There must be no update to W_PARAM_2
	TASSERT(validate_vec_eq(&v2, W2, __arraycount(W2)));

	optimizer_wstate_destroy(ctx, w);
	optimizer_destroy(ctx);

	weights_destroy(dw);
	weights_destroy(w);
}

static void
test_adamw(void)
{
	static const optim_spec_t spec = {
		// Use learning_rate = 0.01 for a greater difference.
		.algo = OPTIM_ADAMW,
		.learning_rate = 0.01,
		.adamw.coupled = true,
	};
	static const fpnum_t W[] = {
		-0.5, 0.1, -0.9, -0.2
	};
	static const fpnum_t DW_ITER1[] = {
		2.3, -1.2, 3.1, 1.5
	};
	static const fpnum_t DW_ITER2[] = {
		0.0, -3.0, 0.0, 1.0
	};
	static const fpnum_t W_ITER1[] = {
		-0.5099499, 0.1099900, -0.9099099, -0.2099800,
	};
	static const fpnum_t W_ITER2[] = {
		-0.5165995, 0.1193760, -0.9165195, -0.2196625,
	};
	static const fpnum_t W_ITER102[] = {
		-1.5077012, 1.0592703, -1.9036412, -1.2171841,
	};
	// Moment estimates after the first iteration (m and v start at 0).
	static const fpnum_t M_ITER1[] = {
		0.23, -0.12, 0.31, 0.15,
	};
	static const fpnum_t V_ITER1[] = {
		0.00529, 0.00144, 0.00961, 0.00225,
	};
	weights_t *w = create_weights(W, sizeof(W), NULL, 0);
	weights_t *dw1 = create_weights(DW_ITER1, sizeof(DW_ITER1), NULL, 0);
	weights_t *dw2 = create_weights(DW_ITER2, sizeof(DW_ITER2), NULL, 0);
	vpu_addr_t v = weights_get_values(w, W_PARAM_WEIGHTS);
	fpnum_t mv[2 * __arraycount(W)];
	optimizer_t *ctx;
	void *state;
	int ret;

	ctx = optimizer_create(&spec);
	TASSERT(ctx);

	ret = optimizer_wstate_init(ctx, w);
	TASSERT(ret == 0);

	/*
	 * Update (first iteration).
	 */
	optimizer_update(ctx, dw1, w);
	TASSERT(vpu_sync() == 0);
	TASSERT(validate_vec_eq(&v, W_ITER1, __arraycount(W_ITER1)));

	/*
	 * The optimizer state must hold the moment estimates.
	 */
	TASSERT(optimizer_wstate_nbytes(ctx, w) ==
	    sizeof(uint64_t) + sizeof(mv));
	state = optimizer_wstate_export(ctx, w);
	TASSERT(state);
	memcpy(mv, (const uint8_t *)state + sizeof(uint64_t), sizeof(mv));
	free(state);

	TASSERT(fpnum_vec_nearly_eq(mv, M_ITER1, __arraycount(M_ITER1)));
	TASSERT(fpnum_vec_nearly_eq(mv + __arraycount(M_ITER1),
	    V_ITER1, __arraycount(V_ITER1)));

	/*
	 * Update (second iteration).
	 */
	optimizer_update(ctx, dw2, w);
	TASSERT(vpu_sync() == 0);
	TASSERT(validate_vec_eq(&v, W_ITER2, __arraycount(W_ITER2)));

	/*
	 * Update: +100 iterations, using dW_1.
	 */
	for (unsigned i = 0; i < 100; i++) {
		optimizer_update(ctx, dw1, w);
	}
	TASSERT(vpu_sync() == 0);
	TASSERT(validate_vec_eq(&v, W_ITER102, __arraycount(W_ITER102)));

	optimizer_wstate_destroy(ctx, w);
	optimizer_destroy(ctx);

	weights_destroy(dw1);
	weights_destroy(dw2);
	weights_destroy(w);
}

static void
test_optim_algo_serialize(const optim_spec_t *spec, const fpnum_t *expected_w)
{
	static const fpnum_t W[] = { 1, 2, 3, 4 };
	static const fpnum_t DW[] = { 0.1, 0.2, 0.3, 0.4 };
	weights_t *w1 = create_weights(W, sizeof(W), NULL, 0);
	weights_t *w2 = create_weights(W, sizeof(W), NULL, 0);
	weights_t *dw = create_weights(DW, sizeof(DW), NULL, 0);
	vpu_addr_t v1 = weights_get_values(w1, W_PARAM_0);
	vpu_addr_t v2 = weights_get_values(w2, W_PARAM_0);
	optimizer_t *optim_1, *optim_2;
	void *state_1, *state_2;
	size_t state_size;
	int ret;

	/*
	 * Initialize #1 and #2 optimizer instances.
	 */
	optim_1 = optimizer_create(spec);
	ret = optimizer_wstate_init(optim_1, w1);
	TASSERT(ret == 0);

	optim_2 = optimizer_create(spec);
	ret = optimizer_wstate_init(optim_2, w2);
	TASSERT(ret == 0);

	// Update #1, but NOT #2; copy the new W1 values to W2.
	optimizer_update(optim_1, dw, w1);
	vec_copy(&v1, &v2, __arraycount(W));

	/*
	 * Export the state of #1 and import into #2.
	 */
	state_size = optimizer_wstate_nbytes(optim_1, w1);
	TASSERT(state_size);
	TASSERT(optimizer_wstate_nbytes(optim_2, w2) == state_size);

	state_1 = optimizer_wstate_export(optim_1, w1);
	TASSERT(state_1);
	optimizer_wstate_import(optim_2, w2, state_1);
	free(state_1);

	/*
	 * Update both #1 and #2.
	 */
	optimizer_update(optim_1, dw, w1);
	optimizer_update(optim_2, dw, w2);
	TASSERT(vpu_sync() == 0);

	/*
	 * Expected:
	 * - The weights should match.
	 * - The state of both should match.
	 */
	TASSERT(validate_vec_eq(&v1, expected_w, __arraycount(W)));
	TASSERT(validate_vec_eq(&v2, expected_w, __arraycount(W)));

	state_1 = optimizer_wstate_export(optim_1, w1);
	state_2 = optimizer_wstate_export(optim_2, w2);
	TASSERT(memcmp(state_1, state_2, state_size) == 0);

	// Cleanup.
	free(state_1);
	free(state_2);

	optimizer_wstate_destroy(optim_1, w1);
	optimizer_wstate_destroy(optim_2, w2);

	optimizer_destroy(optim_1);
	optimizer_destroy(optim_2);

	weights_destroy(w1);
	weights_destroy(w2);
	weights_destroy(dw);
}

static void
test_optim_serialize(void)
{
	static const fpnum_t sgd_w[] = {
		0.8550000191, 1.7100000381, 2.5649998188, 3.4200000763
	};
	static const fpnum_t adamw_w[] = {
		-0.0074740350, 0.9825505018, 1.9725755453, 2.9625999928
	};
	static const optimizer_id_t algos[] = { OPTIM_SGD, OPTIM_ADAMW };
	static const fpnum_t *expected_w[] = { sgd_w, adamw_w };

	for (unsigned i = 0; i < __arraycount(algos); i++) {
		optim_spec_t spec = {
			.algo = algos[i],
			.learning_rate = 0.5,
		};
		switch (spec.algo) {
		case OPTIM_SGD:
			spec.sgd.momentum = 0.9;
			break;
		case OPTIM_ADAMW:
			spec.adamw.coupled = true;
			break;
		default:
			abort();
		}
		test_optim_algo_serialize(&spec, expected_w[i]);
	}
}

int
main(void)
{
	test_sgd();
	test_adamw();
	test_optim_serialize();
	puts("OK");
	return 0;
}
