/*
 * Unit tests: computation graph (multi-edge nodes).
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>
#include <math.h>

#define	_NN_PRIVATE
#include "nn_impl.h"
#include "layer.h"

#include "helpers.h"

static const tensor_dims_t in_dims = {
	.nchan = 1, .height = 1, .width = 1,
};

static void
test_comp_graph_1(void)
{
	/*
	 * Test case: three branches with multiplication where a different
	 * gradient is produced for each branch based on the input X of the
	 * other two branches.
	 *
	 *	   ┌───► B ───┐
	 *	   │          │
	 *	─► A ──► C ───┼─► E
	 *	   |          │
	 *	   └───► D ───┘
	 */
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
			.c = 3,
		},
		[2] = {
			.label = "C",
			.type = "scalar",
			.operation = "add",
			.c = 0.5,
		},
		[3] = {
			.label = "D",
			.type = "scalar",
			.operation = "pow",
			.c = 2,
		},
		[4] = {
			.label = "E",
			.type = "aggregation",
			.operation = "mul",
		},
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 1, 2, 3, -1},  // -> B, C, D
		},
		{
			.layer = 1,  // B
			.links4 = { 4, -1 },  // -> E
		},
		{
			.layer = 2,  // C
			.links4 = { 4, -1 },  // -> E
		},
		{
			.layer = 3,  // D
			.links4 = { 4, -1 },  // -> E
		},
	};
	static const optim_spec_t optim_spec = {
		.algo = OPTIM_SGD,
		.learning_rate = 0.1,
	};
	static const nn_spec_t nn_graph_spec = {
		.batch_size = 1,
		.optimizer = &optim_spec,
		.layers = layer_specs,
		.nlayers = __arraycount(layer_specs),
		.links = adjacency_lists,
		.nlinks = __arraycount(adjacency_lists),
	};
	static const struct {
		const char *	label;
		fpnum_t		output;
		/*
		 * Each slot represents the edge with the target layer
		 * by its index.  Using NaN as an indicator to skip that
		 * edge as non-existent.
		 */
		fpnum_t		grad[5];
	} expected_results[] = {
		{
			.label = "A",
			.output = 2.00,
			.grad = { 114, NAN, NAN, NAN, NAN },
		},
		{
			.label = "B",
			.output = 6.00,
			.grad = { NAN, 30, NAN, NAN, NAN },
		},
		{
			.label = "C",
			.output = 2.50,
			.grad = { NAN, NAN, 24, NAN, NAN },
		},
		{
			.label = "D",
			.output = 4.00,
			.grad = { NAN, NAN, NAN, 60, NAN },
		},
		{
			.label = "E",
			.output = 60.0,
			.grad = { NAN, 10, 24, 15, NAN },
		},
	};
	static const fpnum_t X = 2;
	static const fpnum_t L = 1;
	tensor_t *in, *loss_grad;
	nn_t *nn;

	in = create_test_tensor(1, 1, 1, 1, &X);
	TASSERT(in);

	loss_grad = create_test_tensor(1, 1, 1, 1, &L);
	TASSERT(loss_grad);

	nn = backprop_test_nn(&nn_graph_spec, in, loss_grad, 4);
	TASSERT(nn);

	for (unsigned i = 0; i < __arraycount(expected_results); i++) {
		layer_t *l = nn_lookup_layer(nn, i);

		// Validate output
		TASSERT(validate_tensor(l->output, 1, 1, 1, 1,
		    &expected_results[i].output, sizeof(fpnum_t)));

		// Validate gradients
		for (unsigned m = 0; m < __arraycount(layer_specs); m++) {
			fpnum_t expected_grad = expected_results[i].grad[m];
			tensor_t *grad = layer_get_gradient(l, m);

			if (isnan(expected_grad)) {
				continue;
			}
			TASSERT(validate_tensor(grad, 1, 1, 1, 1,
			    &expected_grad, sizeof(fpnum_t)));
		}
	}

	tensor_destroy(loss_grad);
	tensor_destroy(in);
	nn_destroy(nn);
}

static void
test_comp_graph_2(void)
{
	/*
	 * Test case: multi-output and multi-input layers share an edge.
	 *
	 *	─► A ───────► B ─►
	 *	   |          ▲
	 *	   └───► C ───┘
	 */
	static const layer_spec_t layer_specs[] = {
		[0] = {
			.label = "A",
			.type = "scalar",
			.input = &in_dims,
			.operation = "mul",
			.c = 2,
		},
		[1] = {
			.label = "B",
			.type = "aggregation",
			.operation = "mul",
		},
		[2] = {
			.label = "C",
			.type = "scalar",
			.operation = "pow",
			.c = 2,
		},
	};
	static const layer_links_t adjacency_lists[] = {
		{
			.layer = 0,  // A
			.links4 = { 1, 2, -1},  // -> B, C
		},
		{
			.layer = 2,  // C
			.links4 = { 1, -1},  // -> B
		},
	};
	static const optim_spec_t optim_spec = {
		.algo = OPTIM_SGD,
		.learning_rate = 0.1,
	};
	static const nn_spec_t nn_graph_spec = {
		.batch_size = 1,
		.optimizer = &optim_spec,
		.layers = layer_specs,
		.nlayers = __arraycount(layer_specs),
		.links = adjacency_lists,
		.nlinks = __arraycount(adjacency_lists),
	};
	static const struct {
		const char *	label;
		fpnum_t		output;
		fpnum_t		grad[3];
	} expected_results[] = {
		{
			.label = "A",
			.output = 6,
			.grad = { 216, NAN, NAN },
		},
		{
			.label = "B",
			.output = 216,
			.grad = { 36, NAN, 6 },
		},
		{
			.label = "C",
			.output = 36,
			.grad = { NAN, NAN, 72 },
		},
	};
	static const fpnum_t X = 3;
	static const fpnum_t L = 1;
	tensor_t *in, *loss_grad;
	nn_t *nn;

	in = create_test_tensor(1, 1, 1, 1, &X);
	TASSERT(in);

	loss_grad = create_test_tensor(1, 1, 1, 1, &L);
	TASSERT(loss_grad);

	nn = backprop_test_nn(&nn_graph_spec, in, loss_grad, 3);
	TASSERT(nn);

	for (unsigned i = 0; i < __arraycount(expected_results); i++) {
		layer_t *l = nn_lookup_layer(nn, i);

		// Validate output
		TASSERT(validate_tensor(l->output, 1, 1, 1, 1,
		    &expected_results[i].output, sizeof(fpnum_t)));

		// Validate gradients
		for (unsigned m = 0; m < __arraycount(layer_specs); m++) {
			fpnum_t expected_grad = expected_results[i].grad[m];
			tensor_t *grad = layer_get_gradient(l, m);

			if (isnan(expected_grad)) {
				continue;
			}
			TASSERT(validate_tensor(grad, 1, 1, 1, 1,
			    &expected_grad, sizeof(fpnum_t)));
		}
	}

	tensor_destroy(loss_grad);
	tensor_destroy(in);
	nn_destroy(nn);
}

int
main(void)
{
	test_comp_graph_1();
	test_comp_graph_2();
	puts("OK");
	return 0;
}
