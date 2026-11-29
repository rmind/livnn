/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Layer for elementary mathematical operations and basic aggregations.
 *
 * References:
 *
 *	Terence Parr and Jeremy Howard, (2018), "The Matrix Calculus You
 *	Need For Deep Learning". https://arxiv.org/pdf/1802.01528
 */

#include <stdio.h>
#include <string.h>

#include "nn_impl.h"
#include "layer.h"
#include "vector.h"
#include "tensor.h"
#include "utils.h"

typedef enum {
	OP_NONE = 0,
	OP_ADD,		// +
	OP_MUL,		// *
	OP_POW,		// xᶜ
} operation_id_t;

static const operation_id_t valid_aggr_ops[] = {
	OP_ADD, OP_MUL
};

static const char *operations[] = {
	[OP_ADD]	= "add",
	[OP_MUL]	= "mul",
	// Scalar-layer only:
	[OP_POW]	= "pow",
};

#define	AGGREGATION_TYPE_NAME	"aggregation"

typedef struct {
	operation_id_t	op;
	float		c;

	bool		is_aggr;
	nn_t *		nn;

	struct {
		/* Variables saved for backpropagation. */
		tensor_t *	in;
	} backprop;
} basic_ops_layer_t;

static inline bool
is_valid_aggr_op(operation_id_t op)
{
	for (unsigned i = 0; i < __arraycount(valid_aggr_ops); i++)
		if (valid_aggr_ops[i] == op)
			return true;
	return false;
}

static void *
basic_ops_create(nn_t *nn, const layer_spec_t *spec)
{
	const bool is_aggr = strcmp(spec->type, AGGREGATION_TYPE_NAME) == 0;
	operation_id_t op = OP_NONE;
	basic_ops_layer_t *layer;

	if (!spec->operation) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "layer operation not specified", NULL);
		return NULL;
	}
	for (unsigned i = 0; i < __arraycount(operations); i++) {
		// Get the operation ID.
		if (operations[i] && !strcmp(operations[i], spec->operation)) {
			op = i;
			break;
		}
	}
	if (op == OP_NONE) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "invalid layer operation `%s'", spec->operation);
		return NULL;
	}
	if (is_aggr && !is_valid_aggr_op(op)) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "invalid aggregation operation `%s'", op);
		return NULL;
	}

	if ((layer = calloc(1, sizeof(basic_ops_layer_t))) == NULL) {
		return NULL;
	}
	layer->op = op;
	layer->c = spec->c;

	layer->nn = nn;
	layer->is_aggr = is_aggr;

	return layer;
}

static int
basic_ops_init(void *, unsigned, const tensor_dims_t *in, tensor_dims_t *out)
{
	// Same dimensions
	*out = *in;
	return 0;
}

static void
basic_ops_symbolic_descr(const void *ctx, FILE *fp)
{
	const basic_ops_layer_t *layer = ctx;
	fprintf(fp, "%s", operations[layer->op]);
}

////////////////////////////////////////////////////////////////////////////

__hot_func static int
aggregation_forward(void *ctx, const layer_iter_t *iter,
    tensor_t *in, tensor_t *out, weights_t *)
{
	basic_ops_layer_t *layer = ctx;
	const size_t len = tensor_get_size(in);
	const vpu_addr_t v_in = tensor_get_vals(in);
	vpu_addr_t v_out = tensor_get_vals(out);

	ASSERT(len == tensor_get_size(out));

	/*
	 * Initialize with the values from the first node.
	 */
	if (layer_iter_fanout_begin(iter)) {
		vec_copy(&v_in, &v_out, len);
		return 0;
	}

	switch (layer->op) {
	case OP_ADD:
		// Add the remaining nodes.
		vec_xadd(&v_out, &v_in, len);
		break;
	case OP_MUL:
		// Multiply the remaining nodes.
		vec_xmult(&v_out, &v_in, len);
		break;
	default:
		abort();
	}

	if (nn_backprop_enabled(layer->nn)) {
		/* Save the inputs for backpropagation. */
		layer->backprop.in = in;
	}
	return 0;
}

static int
aggregation_backprop(void *ctx, const layer_iter_t *iter,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *)
{
	const basic_ops_layer_t *layer = ctx;
	const size_t len = tensor_get_size(upstream_grad);
	const vpu_addr_t v_in = tensor_get_vals(upstream_grad);
	vpu_addr_t v_out = tensor_get_vals(downstream_grad);
	layer_t *l, *downstream_layer, **edges;
	size_t count;

	ASSERT(len == tensor_get_size(downstream_grad));

	switch (layer->op) {
	case OP_ADD:
		/*
		 * Addition gate: gradient distributor.
		 *
		 *	∂L/∂X is 1, therefore just propagate ∂L/∂O.
		 */
		vec_copy(&v_in, &v_out, len);
		break;
	case OP_MUL:
		/*
		 * Multiplication gate.
		 *
		 *	∂L/∂Xᵢ = ∂L/∂O · ∏ⱼ≠ᵢ Xⱼ
		 *
		 * That is, all other multipliers, except the term that
		 * is represented by the current edge (branch).
		 */

		vec_copy(&v_in, &v_out, len);

		downstream_layer = layer_iter_getedge(iter);
		edges = layer_iter_getedges(iter, &count);
		for (unsigned i = 0; i < count; i++) {
			if ((l = edges[i]) != downstream_layer) {
				tensor_t *x = layer_get_output(l);
				vpu_addr_t vx = tensor_get_vals(x);
				ASSERT(tensor_get_size(x) == len);
				vec_xmult(&v_out, &vx, len);
			}
		}
		break;
	default:
		abort();
	}
	return 0;
}

static void __constructor
aggregation_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = AGGREGATION_TYPE_NAME,
		.flags = LI_MULTI_INPUT,
		.create = basic_ops_create,
		.init = basic_ops_init,
		.forw_prop = aggregation_forward,
		.back_prop = aggregation_backprop,
		.get_symbolic_descr = basic_ops_symbolic_descr,
	};
	layer_ops_register(&ops);
}

////////////////////////////////////////////////////////////////////////////

__hot_func static int
scalar_forward(void *ctx, const layer_iter_t *,
    tensor_t *in, tensor_t *out, weights_t *)
{
	basic_ops_layer_t *layer = ctx;
	const size_t len = tensor_get_size(in);
	const vpu_addr_t v_in = tensor_get_vals(in);
	vpu_addr_t v_out = tensor_get_vals(out);
	const float c = layer->c;

	ASSERT(len == tensor_get_size(out));
	vec_copy(&v_in, &v_out, len);

	switch (layer->op) {
	case OP_ADD:
		vec_xaddc(&v_out, len, c);
		break;
	case OP_MUL:
		vec_xmultc(&v_out, len, c);
		break;
	case OP_POW:
		/*
		 * TODO: Think how to handle the possibility of division
		 * by zero gracefully when c < 0.  Also, the same numeric
		 * stability problem with derivative, if x is negative
		 * and c is fractional.
		 */
		vec_xpow(&v_out, len, c);
		break;
	default:
		abort();
	}

	if (nn_backprop_enabled(layer->nn)) {
		/* Save the inputs for backpropagation. */
		layer->backprop.in = in;
	}
	return 0;
}

static int
scalar_backprop(void *ctx, const layer_iter_t *,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *)
{
	const basic_ops_layer_t *layer = ctx;
	const size_t len = tensor_get_size(upstream_grad);
	const vpu_addr_t v_in = tensor_get_vals(upstream_grad);
	vpu_addr_t v_out = tensor_get_vals(downstream_grad);
	const float c = layer->c;
	vpu_addr_t vx;

	ASSERT(len == tensor_get_size(downstream_grad));
	vec_copy(&v_in, &v_out, len);

	switch (layer->op) {
	case OP_ADD:
		// ∂L/∂X = ∂L/∂O
		break;
	case OP_MUL:
		// ∂L/∂X = ∂L/∂Y · c
		vec_xmultc(&v_out, len, c);
		break;
	case OP_POW:
		/*
		 * Downstream gradient of Xᶜ:
		 *
		 *	∂L/∂X = ∂L/∂O · c · X^(c−1)
		 */
		vx = tensor_get_vals(layer->backprop.in);
		vec_copy(&vx, &v_out, len);
		vec_xpow(&v_out, len, c - 1);  // = X^(c−1)
		vec_xmult(&v_out, &v_in, len);  // *= ∂L/∂O
		vec_xmultc(&v_out, len, c);  // *= c
		break;
	default:
		abort();
	}
	return 0;
}

static void __constructor
scalar_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "scalar",
		.create = basic_ops_create,
		.init = basic_ops_init,
		.forw_prop = scalar_forward,
		.back_prop = scalar_backprop,
		.get_symbolic_descr = basic_ops_symbolic_descr,
	};
	layer_ops_register(&ops);
}
