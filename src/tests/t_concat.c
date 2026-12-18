/*
 * Unit tests: concatenation layer.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>

#define	_NN_PRIVATE
#include "nn_impl.h"
#include "layer.h"

#include "helpers.h"

static void
test_concat_1(void)
{
	/*
	 * Test case: concatenate three branches along the channels.
	 *
	 *	   ┌───► B ───┐
	 *	─► A ──► C ───┼─► E
	 *	   └───► D ───┘
	 */
	static const tensor_dims_t in_dims = {
		.nchan = 2, .height = 1, .width = 2,
	};
	static const layer_spec_t layer_specs[] = {
		[0] = {
			.label = "A",
			.type = "scalar",
			.input = &in_dims,
			.operation = "mul",
			.c = 1,
		},
		[1] = {
			.label = "B",
			.type = "scalar",
			.operation = "mul",
			.c = 1,
		},
		[2] = {
			.label = "C",
			.type = "scalar",
			.operation = "mul",
			.c = 1,
		},
		[3] = {
			.label = "D",
			.type = "scalar",
			.operation = "mul",
			.c = 1,
		},
		[4] = {
			.label = "E",
			.type = "concat",
		},
	};
	static const layer_links_t adjacency_lists[] = {
		{ .layer = 0, .links4 = { 1, 2, 3, -1 } },  // A -> B, C, D
		{ .layer = 1, .links4 = { 4, -1 } },  // B -> E
		{ .layer = 2, .links4 = { 4, -1 } },  // C -> E
		{ .layer = 3, .links4 = { 4, -1 } },  // D -> E
	};
	static const optim_spec_t optim_spec = {
		.algo = OPTIM_SGD,
		.learning_rate = 0.1,
	};
	static const nn_spec_t nn_graph_spec = {
		.batch_size = 2,
		.optimizer = &optim_spec,
		.layers = layer_specs,
		.nlayers = __arraycount(layer_specs),
		.links = adjacency_lists,
		.nlinks = __arraycount(adjacency_lists),
	};
	static const fpnum_t X[] = {
		1, 2, 3, 4,
		5, 6, 7, 8,
	};
	static const fpnum_t L[] = {
		1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
		13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
	};
	static const fpnum_t expected_out[] = {  // [B | C | D] per item
		1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,
		5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8,
	};
	static const fpnum_t expexted_grads[][8] = {
		{ 1, 2, 3, 4, 13, 14, 15, 16 },  // E -> B
		{ 5, 6, 7, 8, 17, 18, 19, 20 },  // E -> C
		{ 9, 10, 11, 12, 21, 22, 23, 24 },  // E -> D
	};
	static const fpnum_t expected_grad_a[] = {  // gB + gC + gD
		15, 18, 21, 24,
		51, 54, 57, 60,
	};
	tensor_t *in, *loss_grad;
	layer_t *l;
	nn_t *nn;

	in = create_test_tensor(2, 2, 1, 2, X);
	TASSERT(in);

	loss_grad = create_test_tensor(2, 6, 1, 2, L);
	TASSERT(loss_grad);

	nn = backprop_test_nn(&nn_graph_spec, in, loss_grad, 4);
	TASSERT(nn);

	l = nn_lookup_layer(nn, 4);
	TASSERT(validate_tensor(l->output, 2, 6, 1, 2,
	    expected_out, sizeof(expected_out)));

	for (unsigned i = 0; i < __arraycount(expexted_grads); i++) {
		TASSERT(validate_tensor(layer_get_gradient(l, i + 1),
		    2, 2, 1, 2, expexted_grads[i], sizeof(expexted_grads[i])));
	}

	l = nn_lookup_layer(nn, 0);
	TASSERT(validate_tensor(layer_get_gradient(l, 0), 2, 2, 1, 2,
	    expected_grad_a, sizeof(expected_grad_a)));

	tensor_destroy(loss_grad);
	tensor_destroy(in);
	nn_destroy(nn);
}

static void
test_concat_2(void)
{
	/*
	 * Test case: concatenate inputs with different number of channels
	 * (D has 2 channels, C has 1 channel).  The order of the inputs is
	 * the order of the edges: D -> E is listed before C -> E.
	 *
	 *	   ┌───► B ───► D ───┐
	 *	─► A        ▲        ├─► E
	 *	   └───► C ─┴────────┘
	 */
	static const tensor_dims_t in_dims_1ch = {
		.nchan = 1, .height = 1, .width = 2,
	};
	static const layer_spec_t layer_specs[] = {
		[0] = {
			.label = "A",
			.type = "scalar",
			.input = &in_dims_1ch,
			.operation = "mul",
			.c = 1,
		},
		[1] = {
			.label = "B",
			.type = "scalar",
			.operation = "mul",
			.c = 1,
		},
		[2] = {
			.label = "C",
			.type = "scalar",
			.operation = "mul",
			.c = 1,
		},
		[3] = {
			.label = "D",
			.type = "concat",
		},
		[4] = {
			.label = "E",
			.type = "concat",
		},
	};
	static const layer_links_t adjacency_lists[] = {
		{ .layer = 0, .links4 = { 1, 2, -1 } },  // A -> B, C
		{ .layer = 1, .links4 = { 3, -1 } },  // B -> D
		{ .layer = 3, .links4 = { 4, -1 } },  // D -> E
		{ .layer = 2, .links4 = { 3, 4, -1 } },  // C -> D, E
	};
	static const optim_spec_t optim_spec = {
		.algo = OPTIM_SGD,
		.learning_rate = 0.1,
	};
	static const nn_spec_t nn_graph_spec = {
		.batch_size = 2,
		.optimizer = &optim_spec,
		.layers = layer_specs,
		.nlayers = __arraycount(layer_specs),
		.links = adjacency_lists,
		.nlinks = __arraycount(adjacency_lists),
	};
	static const fpnum_t X[] = {
		1, 2,
		3, 4,
	};
	static const fpnum_t L[] = {
		1, 2, 3, 4, 5, 6,
		7, 8, 9, 10, 11, 12,
	};
	static const fpnum_t expected_out[] = {
		1, 2, 1, 2, 1, 2,
		3, 4, 3, 4, 3, 4,
	};
	static const fpnum_t expected_grad_ed[] = { 1, 2, 3, 4, 7, 8, 9, 10 };
	static const fpnum_t expected_grad_ec[] = { 5, 6, 11, 12 };
	static const fpnum_t expected_grad_db[] = { 1, 2, 7, 8 };
	static const fpnum_t expected_grad_dc[] = { 3, 4, 9, 10 };
	static const fpnum_t expected_grad_a[] = { 9, 12, 27, 30 };
	tensor_t *in, *loss_grad;
	layer_t *l;
	nn_t *nn;

	in = create_test_tensor(2, 1, 1, 2, X);
	TASSERT(in);

	loss_grad = create_test_tensor(2, 3, 1, 2, L);
	TASSERT(loss_grad);

	nn = backprop_test_nn(&nn_graph_spec, in, loss_grad, 4);
	TASSERT(nn);

	l = nn_lookup_layer(nn, 4);  // E
	TASSERT(validate_tensor(l->output, 2, 3, 1, 2,
	    expected_out, sizeof(expected_out)));
	TASSERT(validate_tensor(layer_get_gradient(l, 3), 2, 2, 1, 2,
	    expected_grad_ed, sizeof(expected_grad_ed)));
	TASSERT(validate_tensor(layer_get_gradient(l, 2), 2, 1, 1, 2,
	    expected_grad_ec, sizeof(expected_grad_ec)));

	l = nn_lookup_layer(nn, 3);  // D
	TASSERT(validate_tensor(layer_get_gradient(l, 1), 2, 1, 1, 2,
	    expected_grad_db, sizeof(expected_grad_db)));
	TASSERT(validate_tensor(layer_get_gradient(l, 2), 2, 1, 1, 2,
	    expected_grad_dc, sizeof(expected_grad_dc)));

	l = nn_lookup_layer(nn, 0);  // A
	TASSERT(validate_tensor(layer_get_gradient(l, 0), 2, 1, 1, 2,
	    expected_grad_a, sizeof(expected_grad_a)));

	tensor_destroy(loss_grad);
	tensor_destroy(in);
	nn_destroy(nn);
}

int
main(void)
{
	test_concat_1();
	test_concat_2();
	puts("OK");
	return 0;
}
