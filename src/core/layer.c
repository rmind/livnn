/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * NN layers.
 *
 * A quick recap: neural networks consist of neurons that have learnable
 * weights and biases.  Each neuron receives some input, performs a matrix
 * dot product and typically follows it with a non-linearity.
 *
 * General references:
 *
 *	Yann LeCun, Koray Kavukcuoglu, Clement Farabet, (2010),
 *	"Convolutional networks and applications in vision".
 *	https://cseweb.ucsd.edu/~gary/cs200/s12/lecun-iscas-10.pdf
 *
 *	Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton, (2012),
 *	"ImageNet Classification with Deep Convolutional Neural Networks".
 *	https://dl.acm.org/doi/10.5555/2999134.2999257
 */

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>

#define	_NN_PRIVATE
#include "nn_impl.h"
#include "tensor.h"
#include "layer.h"
#include "utils.h"

#define	LAYER_OPS_MAX		256

static unsigned			layer_ops_count = 0;
static const layer_ops_t *	layer_ops[LAYER_OPS_MAX];

static char *	layer_make_label(layer_t *);

layer_t *
layer_create(nn_t *nn, const layer_spec_t *spec, unsigned flags,
    unsigned index, unsigned nlinks, unsigned nparents)
{
	const unsigned n = nlinks + nparents;
	layer_t *l;

	l = calloc(1, offsetof(layer_t, links[n]));
	if (!l) {
		return NULL;
	}
	l->spec = spec;
	l->flags = flags;
	l->index = index;
	l->nlinks = nlinks;
	l->nparents = nparents;
	l->parents = l->links + nlinks;

	if ((l->ops = layer_ops_lookup(spec->type)) == NULL) {
		nn_decl_errx(nn, NN_ERR_INVALID, "invalid layer "
		    "type `%s' (not found)", spec->type);
		goto err;
	}
	if ((l->ctx = l->ops->create(nn, l->spec)) == NULL) {
		goto err;
	}
	if ((l->label = layer_make_label(l)) == NULL) {
		goto err;
	}
	if (spec->input) {
		if ((l->flags & L_NN_IN) == 0) {
			nn_decl_errx(nn, NN_ERR_INVALID,
			    "input dimensions specified for non-input layer %s",
			    l->label);
			goto err;
		}
		// Set the input tensor dimensions for an input layer.
		memcpy(&l->input, spec->input, sizeof(tensor_dims_t));
	}
	return l;
err:
	layer_destroy(l);
	return NULL;
}

void
layer_release_x(layer_t *l)
{
	if (l->input_x_ref) {
		ASSERT(l->ops->flags & LI_SAVE_X_REF);
		tensor_decref(l->input_x_ref);
		l->input_x_ref = NULL;
	}
}

void
layer_destroy(layer_t *l)
{
	if (l->ops) {
		if (l->ops->destroy) {
			// Call the destructor with the context.
			l->ops->destroy(l->ctx);
		} else {
			// Otherwise, free the context (if any).
			free(l->ctx);
		}
		layer_release_x(l);
	}
	free(l->label);
	free(l);
}

static char *
layer_make_label(layer_t *l)
{
	char *label = NULL;
	size_t len = 0;
	FILE *fp;

	if ((fp = open_memstream(&label, &len)) == NULL) {
		return NULL;
	}

	/*
	 * Format (note: label is optional):
	 *
	 *	<label>/<id>/<type>:<hyperparam-description>
	 *
	 * Example:
	 *
	 *	B/1/conv2d:3x3x64-1
	 */
	fprintf(fp, "%s/%u/%s", l->spec->label ? l->spec->label : "",
	    l->index, l->ops->type);
	if (l->ops->get_symbolic_descr) {
		fputc(':', fp);
		l->ops->get_symbolic_descr(l->ctx, fp);
	}
	fclose(fp);
	return label;
}

/*
 * layer_get_x() / layer_get_w(): get the layer's original input X
 * or the weights W.  Layer implementations can use these functions
 * during the backpropagation.
 *
 * => Only the single-input layers may use layer_get_x().
 */

tensor_t *
layer_get_x(layer_t *l)
{
	ASSERT((l->flags & L_MULTI_IN) == 0);

	if ((l->ops->flags & LI_SAVE_X_REF) == 0) {
		return NULL;  // guard (must not be called if flag not set)
	}
	if (l->nparents) {
		/*
		 * Parent's output is this layer's input.  Note: this layer
		 * can have only one parent, per API conditions.
		 */
		layer_t *origin = l->parents[0];
		ASSERT(l->nparents == 1);
		return origin->output;
	}
	return l->input_x_ref;
}

weights_t *
layer_get_w(layer_t *l)
{
	return l->weights;
}

/*
 * Layer helpers.
 */

__dso_public const char *
layer_get_label(const layer_t *l)
{
	return l->label;
}

/*
 * layer_get_output: get the layer's output tensor.
 */
__dso_public tensor_t *
layer_get_output(const layer_t *l)
{
	ASSERT(l->output);
	return l->output;
}

/*
 * layer_get_weights: get the weights of this layer.
 */
__dso_public tensor_t *
layer_get_weights(const layer_t *l, unsigned i)
{
	return weights_to_tensor(l->weights, i);
}

/*
 * layer_get_gradient: get the (downstream) gradient of this layer.
 *
 * If there are multiple incoming links to this layer, the parent layer
 * index (ID) should be specified to indicate which edge (branch) of graph
 * should be looked up.
 */
__dso_public tensor_t *
layer_get_gradient(const layer_t *l, unsigned edge_layer_id)
{
	const unsigned id = edge_layer_id;
	unsigned ngrads;

	// Check that the backpropagation was initialized.
	if (!l->downstream_grads) {
		return NULL;
	}

	// Single downstream gradient (sole edge to the parent layer).
	if ((ngrads = deque_count(l->downstream_grads)) == 1) {
		return deque_get(l->downstream_grads, 0);
	}

	// Multi-input layer with multiple gradients; there must be a map.
	ASSERT(ngrads > 0);
	ASSERT(l->downstream_grad_map);

	// Note: if the layer ID is invalid, we will return NULL.
	return rhashmap_get(l->downstream_grad_map, &id, sizeof(id));
}

/*
 * layer_get_local_grads: get the local gradients of this layer.
 */
__dso_public tensor_t *
layer_get_local_grads(const layer_t *l, unsigned i)
{
	return l->local_grads ? weights_to_tensor(l->local_grads, i) : NULL;
}

/*
 * Layer operations.
 */

const layer_ops_t *
layer_ops_lookup(const char *type)
{
	for (unsigned i = 0; i < layer_ops_count; i++) {
		const layer_ops_t *ops = layer_ops[i];

		if (strcmp(ops->type, type) == 0) {
			return ops;
		}
	}
	return NULL;
}

int
layer_ops_register(const layer_ops_t *ops)
{
	if (layer_ops_count == LAYER_OPS_MAX) {
		// No more slots.
		return -1;
	}
	if (!ops->type || layer_ops_lookup(ops->type)) {
		// Duplicate.
		return -1;
	}
	if ((ops->flags & LI_SAVE_X_REF) != 0 &&
	    (ops->flags & LI_MULTI_INPUT) != 0) {
		// Mutually exclusive flags.
		return -1;
	}
	layer_ops[layer_ops_count++] = ops;
	return 0;
}

/*
 * Misc.
 */

void
layer_print_info(FILE *fp, const layer_t *layer, tensor_dims_t *in)
{
	tensor_dims_t *out = layer->output ? &layer->output->dims : NULL;

	fprintf(fp, "  %s ", layer->label);
	if (in && out) {
		fprintf(fp, "\n    => %ux%ux%u",
		    out->width, out->height, out->nchan);
		if (layer->weights) {
			fprintf(fp, " (params: %zu)",
			    weights_total_size(layer->weights));
		}
		memcpy(in, out, sizeof(tensor_dims_t));
	}
	fprintf(fp, "\n");
}
