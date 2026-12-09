/*
 * Unit tests: weights storage.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <unistd.h>

#define	_NN_PRIVATE
#include "nn_impl.h"
#include "storage.h"

#include "helpers.h"

static const uint8_t W_FILE_CONTENT[] = {
	// weights_hdr_t:
	0x4c, 0x49, 0x56, 0x4e, 0x4e, 0x57,  // mark
	0x01,  // ver
	0x00,  // reserved
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7c,  // data_len
	0x00, 0x00, 0x00, 0x02,  // nblocks
	0x00, 0x00, 0x00, 0x00,  // reserved
	// block_spec_t [0]:
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06,  // w_size
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04,  // b_size
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // a_size
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // optim state size
	// block_spec_t [1]:
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,

	// weights [0]:
	0x0a, 0xd7, 0x23, 0x3c,
	0x0a, 0xd7, 0xa3, 0xbc,
	0x8f, 0xc2, 0xf5, 0x3c,
	0x00, 0x00, 0x80, 0xbf,
	0x00, 0x00, 0x00, 0xbf,
	0x00, 0x00, 0x80, 0xbf,

	0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x80, 0xbf,
	0x00, 0x00, 0x00, 0x40,
	0x00, 0x00, 0x00, 0x3f,

	// weights [1]:
	0x29, 0x5c, 0x8f, 0x3d,
	0x00, 0x00, 0x80, 0xbf,
	0x00, 0x00, 0x00, 0xbf,

	0x66, 0x66, 0x66, 0xbf,
	0x9a, 0x99, 0x19, 0xbf,
};

static const fpnum_t W1[] = { 0.01, -0.02, 0.03, -1.0, -0.5, -1.0 };
static const fpnum_t B1[] = { 0, -1, 2, 0.5 };

static const fpnum_t W2[] = { 0.07, -1.0, -0.5 };
static const fpnum_t B2[] = { -0.9, -0.6 };

static nn_t *
get_test_nn(void)
{
	static const optim_spec_t optin_spec = {
		.algo = OPTIM_SGD,
		.learning_rate = 0.1,
		.sgd.momentum = 0.5,
	};
	static const nn_spec_t test_spec = {
		.layers = NULL,
		.nlayers = 0,
	};
	nn_t *nn = nn_create(&test_spec);
	layer_t *l1, *l2;

	register_dummy_layer();

	l1 = get_dummy_layer(nn);
	l1->weights = create_weights(W1, sizeof(W1), B1, sizeof(B1));

	l2 = get_dummy_layer(nn);
	l2->weights = create_weights(W2, sizeof(W2), B2, sizeof(B2));

	nn->optimizer = optimizer_create(&optin_spec);

	// XXX
	nn->nlayers = 2;
	deque_push(nn->graph.index_layers, l1);
	deque_push(nn->graph.index_layers, l2);

	return nn;
}

static void
store_load_test_1(void)
{
	const char *tmpfile = get_tmpfile("store_load_test_1.w");
	nn_t *nn = get_test_nn();
	weights_t *w1, *w2;
	vpu_addr_t w1_v, b1_v, w2_v, b2_v;
	size_t len;
	void *buf;
	int ret;

	// Store the weights into a file.
	ret = weights_store_f(nn, tmpfile);
	TASSERT(ret == 0);

	// Verify the binary.
	buf = fs_read_file(tmpfile, &len);
	TASSERT(sizeof(W_FILE_CONTENT) == len);
	TASSERT(memcmp(W_FILE_CONTENT, buf, len) == 0);
	free(buf);

	// Zero the in-memory weights.
	w1 = nn_lookup_layer(nn, 0)->weights;
	weights_zero(w1);

	w2 = nn_lookup_layer(nn, 1)->weights;
	weights_zero(w2);

	// Load the weights from the file.
	ret = weights_load_f(nn, tmpfile);
	TASSERT(ret == 0);

	// Verify the in-memory weights.
	w1_v = weights_get_values(w1, W_PARAM_WEIGHTS);
	TASSERT(validate_vec_eq(&w1_v, W1, __arraycount(W1)));

	b1_v = weights_get_values(w1, W_PARAM_BIAS);
	TASSERT(validate_vec_eq(&b1_v, B1, __arraycount(B1)));

	w2_v = weights_get_values(w2, W_PARAM_WEIGHTS);
	TASSERT(validate_vec_eq(&w2_v, W2, __arraycount(W2)));

	b2_v = weights_get_values(w2, W_PARAM_BIAS);
	TASSERT(validate_vec_eq(&b2_v, B2, __arraycount(B2)));

	nn_destroy(nn);
}

static void
store_load_test_2(void)
{
	const char *tmpfile = get_tmpfile("store_load_test_2.w");
	static const weight_init_t ws = {
		.param_init_func = init_test_weights,
	};
	static const tensor_dims_t in_dims = {
		.nchan = 1, .height = 1, .width = 3,
	};
	static const layer_spec_t layer_spec[] = {
		{
			.type = "linear",
			.input = &in_dims,
			.outputs = 2,
			.weight_init = &ws,
		},
	};
	static const optim_spec_t optim_spec = {
		.algo = OPTIM_SGD,
		.sgd.momentum = 0.9,
	};
	static const nn_spec_t spec = {
		.batch_size = 1,
		.optimizer = &optim_spec,
		.layers = layer_spec,
		.nlayers = __arraycount(layer_spec),
	};
	static const fpnum_t DW[] = { 10, -20, 10, -20, 10, -20 };
	static const fpnum_t DB[] = { 300, 400 };
	static const fpnum_t os[] = {
		-0.1, 0.2, -0.1, 0.2, -0.1, 0.2, -3.0, -4.0,
	};
	static const fpnum_t uw[] = { 0.0, 0.4, 0.2, 0.6, 0.4, 0.8 };
	static const fpnum_t ub[] = { -2, -2 };
	size_t os_nbytes;
	weights_param_t w, b;
	nn_t *nn0, *nn1;
	weights_t *dw;
	void *state;
	layer_t *l;
	int ret;

	/*
	 * Test NN with custom weights and simulated optimizer update.
	 */
	nn0 = nn_create(&spec);
	TASSERT(nn0);

	ret = nn_init(nn0, true);
	TASSERT(ret == 0);

	l = nn_lookup_layer(nn0, 0);
	dw = create_weights_aux(DW, sizeof(DW), DB, sizeof(DB), NULL, 0);
	optimizer_update(nn0->optimizer, dw, l->weights);
	weights_destroy(dw);

	ret = nn_save(nn0, tmpfile);
	TASSERT(ret == 0);
	nn_destroy(nn0);

	/*
	 * Another NN and load the weights.
	 */
	nn1 = nn_create(&spec);
	TASSERT(nn1);

	ret = nn_init(nn1, true);
	TASSERT(ret == 0);

	ret = nn_load(nn1, tmpfile);
	TASSERT(ret == 0);

	/*
	 * Verify the weights.
	 */
	l = nn_lookup_layer(nn1, 0);
	TASSERT(l->local_grads);

	w = weights_get(l->weights, W_PARAM_0);
	TASSERT(w.size == __arraycount(uw));
	TASSERT(validate_vec_eq(&w.values, uw, w.size));

	b = weights_get(l->weights, W_PARAM_1);
	TASSERT(b.size == __arraycount(ub));
	TASSERT(validate_vec_eq(&b.values, ub, b.size));

	/*
	 * Verify the optimizer state.
	 */
	os_nbytes = optimizer_wstate_nbytes(nn1->optimizer, l->weights);
	TASSERT(os_nbytes == sizeof(os));

	state = optimizer_wstate_export(nn1->optimizer, l->weights);
	TASSERT(state && fpnum_vec_nearly_eq(state, os, __arraycount(os)));
	free(state);

	nn_destroy(nn1);
}

int
main(void)
{
	store_load_test_1();
	store_load_test_2();
	puts("OK");
	return 0;
}
