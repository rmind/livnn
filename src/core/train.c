/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Training / back-propagation.
 *
 * - Implements the traversal of the neural network nodes (computational
 *   graph of layers) to compute the gradients (derivatives) and update the
 *   weights (parameters) using stochastic optimization (gradient descent).
 *
 * - Back-propagation is a recursive application of the *chain rule* on
 *   a computational graph to get the gradients of all inputs and learnable
 *   parameters (weights).  The partial derivatives for weights are also
 *   called "local" gradients.
 *
 * Naming convention, notation and terminology:
 *
 *	X – input to a layer
 *	O – output of a layer
 *	W – weights / learnable parameters
 *	L – the loss function
 *
 *	∂L/∂O – the loss gradient
 *	∂L/∂X – gradient of the input
 *	∂L/∂W – local gradients (or a partial derivative w.r.t. weights)
 *	∂L/∂B – referring specifically to partial derivative w.r.t bias
 *
 *	Upstream gradient – is a gradient that is fed to a layer (node
 *	in the computation graph) during backpropagation; therefore, the
 *	very first upstream gradient is ∂L/∂O.
 *
 *	Downstream gradient – is the gradient of input (∂L/∂X) that gets
 *	propagated (traversing backwards) in the computational graph.
 *	Therefore, it becomes an upstream gradient for the preceding node(s).
 *
 * References:
 *
 *	David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams, (1986),
 *	"Learning representations by back-propagating errors",
 *	https://www.nature.com/articles/323533a0
 *
 *	Yoshua Bengio, (2012), "Practical Recommendations for Gradient-Based
 *	Training of Deep Architectures". https://arxiv.org/pdf/1206.5533
 */

#include <stdio.h>
#include <stdlib.h>

#define _NN_PRIVATE
#include "nn_impl.h"
#include "vector.h"
#include "layer.h"
#include "utils.h"

/*
 * collect_upstream_grad: get the upstream gradient.
 *
 * - For a layer, the upstream gradient is the downstream gradient of the
 *   origin (during backpropagation, that means a child node).  If the layer
 *   is multi-output (L_MULTI_OUT), then we need to find the downstream
 *   gradient of each origin.
 *
 * - Multi-output layer (L_MULTI_OUT) is a copy gate, therefore all its
 *   upstream gradients are added together (multivariable chain rule).
 *   This means that, whether the layer has one edge or multiple edges,
 *   we can just produce one upstream gradient.
 */
static inline tensor_t *
collect_upstream_grad(layer_t *l)
{
	vpu_addr_t v_out;
	size_t len;

	// Invariant: not an output layer (handled by the caller).
	ASSERT((l->flags & L_NN_OUT) == 0);
	ASSERT(l->nlinks > 0);

	if ((l->flags & L_MULTI_OUT) == 0) {
		// Single downstream gradient at the origin (upstream) layer.
		layer_t *upstream_layer = l->links[0];
		ASSERT(l->nlinks == 1);
		return layer_get_gradient(upstream_layer, l->index);
	}
	ASSERT(l->flags & L_MULTI_OUT);
	ASSERT(l->nlinks > 1);

	/*
	 * Sum all the origin gradients using a dedicated buffer.
	 */
	ASSERT(l->upstream_buf);
	v_out = tensor_get_vals(l->upstream_buf);
	len = tensor_get_size(l->upstream_buf);

	for (unsigned i = 0; i < l->nlinks; i++) {
		layer_t *upstream_layer = l->links[i];
		vpu_addr_t vgrad;
		tensor_t *grad;

		grad = layer_get_gradient(upstream_layer, l->index);
		ASSERT(grad);
		vgrad = tensor_get_vals(grad);

		ASSERT(tensor_get_size(grad) == len);
		if (i == 0) {
			// Initialize with the first upstream grad.
			vec_copy(&vgrad, &v_out, len);
		} else {
			// Add the remaining upstream gradients.
			vec_xadd(&v_out, &vgrad, len);
		}
	}
	return l->upstream_buf;
}

/*
 * nn_backprop: run the backpropagation, starting from the given layer in
 * the computational graph with the initial upstream gradient provided.
 */
__dso_public int
nn_backprop(nn_t *nn, layer_t *initial_layer, tensor_t *initial_upstream_grad)
{
	layer_t *l;
	layer_iter_t *iter;
	int ret = 0;

	if (!nn_backprop_enabled(nn)) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "NN is not initialized for backpropagation", NULL);
		return -1;
	}
	if (initial_upstream_grad->batch_size != nn->batch_size) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "upstream gradient batch size and NN batch size mismatch",
		    NULL);
		return -1;
	}

	/*
	 * Notes on multi-edge nodes in the computational graph during
	 * the backpropagation.
	 *
	 * - Multi-output layers (L_MULTI_OUT) are _copy gates_, therefore
	 *   they sum all upstream gradients.  We do it here, using the
	 *   dedicated buffer (layer_t::upstream_buf).
	 *
	 * - Multi-input layers (L_MULTI_IN): must compute and distribute
	 *   the gradients based on their aggregation operation.  Each edge
	 *   may have its own value, therefore:
	 *
	 *	1) Backprop operation must be invoked for each link (parent).
	 *	We also indicate whether it's the first/last edge.
	 *
	 *	2) For each edge (parent), we must provide a separate buffer
	 *	for the downstream gradients (layer_t::downstream_grads of
	 *	tensors is used for that).
	 */
	iter = layer_iter_create(&nn->graph, initial_layer, LAYER_ITER_BACK);
	while ((l = layer_iter_next(iter)) != NULL) {
		tensor_t *upstream_grad;
		unsigned ngrads;

		app_dbgx("backpropagation %s", l->label);

		/*
		 * Get the upstream gradient.
		 */
		ASSERT(l->nlinks || (l->flags & L_NN_OUT) != 0);
		upstream_grad = l->nlinks ?
		    collect_upstream_grad(l) : initial_upstream_grad;

		/*
		 * Diagnostic checks:
		 * - Upstream gradient ∂L/∂O must have the same shape as O.
		 * - Local gradient ∂L/∂W must have the shape as W.
		 */
		ASSERT(tensor_eq_dims(&upstream_grad->dims, &l->output->dims));
		ASSERT(weights_is_eq_spec(l->weights, l->local_grads));

		if ((l->flags & L_NN_IN) != 0 &&
		    (l->ops->flags & LI_SAVE_X_REF) != 0 &&
		    !l->input_x_ref) {
			nn_decl_errx(nn, NN_ERR_INVALID,
			    "backpropagation can be invoked only once "
			    "after the forward pass", NULL);
			ret = -1;
			goto out;
		}

		// Zero the gradient buffers.
		if (l->local_grads) {
			weights_zero(l->local_grads);
		}

		ngrads = deque_count(l->downstream_grads);
		ASSERT(ngrads == 1 || (l->flags & L_MULTI_IN) != 0);
		ASSERT(ngrads == l->nparents || (l->flags & L_NN_IN) != 0);

		for (unsigned i = 0; i < ngrads; i++) {
			tensor_t *downstream_grad;

			downstream_grad = deque_get(l->downstream_grads, i);
			ASSERT(downstream_grad);
			ASSERT(tensor_eq_dims(&downstream_grad->dims,
			    l->nparents ? &l->parents[i]->output->dims :
			    &l->input));

			// The edge layer is the downstream layer.
			if (l->nparents) {
				layer_t *downstream_layer = l->parents[i];
				layer_iter_setedge(iter, downstream_layer, i);
			}

			// Layer back-propagation.
			if (l->ops->back_prop(l->ctx, iter, upstream_grad,
			    downstream_grad, l->local_grads) != 0) {
				ret = -1;
				goto out;
			}
		}

		// Release the reference on input X tensor.
		layer_release_x(l);

		vpu_sync();
	}
out:
	layer_iter_destroy(iter);
	return ret;
}

static inline int
backprop_minibatch(nn_t *nn, dataset_batch_t *batch, layer_t *l)
{
	training_ctx_t *ctx = &nn->training_ctx;
	tensor_t *grad = nn->loss_grad, *scores = l->output;
	const fpnum_t *tvec = dataset_batch_targets(batch);

	/* The last layer must be a "loss" layer, in our design. */
	ASSERT(l->flags & L_NN_OUT);
	ASSERT(l->ops->compute_loss);
	ASSERT(tensor_get_size(scores) == tensor_get_size(grad));
	ASSERT(tensor_get_ivolume(scores) ==
	    dataset_target_count(nn->training_ctx.ds));
	ASSERT(nn_backprop_enabled(nn));  // X reference depends on this

	/*
	 * Calculate the loss.  Normally, it will take the mean of the
	 * mini-batch.
	 *
	 * The loss gradient (∂L/∂O) becomes the first upstream gradient.
	 * It is also sometimes called "delta".
	 */
	ctx->loss = l->ops->compute_loss(l->ctx, l, scores, tvec, grad);

	/*
	 * Run the backpropagation, starting with the loss layer and
	 * the first upstream gradient.
	 */
	return nn_backprop(nn, l, grad);
}

/*
 * train_minibatch: take a tensor (with a mini batch), run feed-forward,
 * calculate the loss and run backpropagation.
 */
static inline int
train_minibatch(nn_t *nn, dataset_batch_t *batch)
{
	layer_graph_t *graph = &nn->graph;
	tensor_t *in = dataset_batch_tensor(batch);

	/*
	 * Feed-forward.  Restore the batch size, because:
	 *
	 * - It might have changed if nn_run() was invoked.
	 * - The last item in the dataset might have a lower batch size.
	 */
	if (nn_adj_batchsize(nn, in) != 0) {
		return -1;
	}
	if (nn_feed_forward(nn, nn->graph.input, in) != 0) {
		return -1;
	}

	/*
	 * Backpropagation.  Compute the gradients.
	 */
	for (unsigned i = 0; i < deque_count(graph->out_layers); i++) {
		layer_t *loss_layer = deque_get(graph->out_layers, i);

		if (backprop_minibatch(nn, batch, loss_layer) == -1) {
			return -1;
		}
	}

	/*
	 * Optimizer.  Update the learnable parameters (weights and biases).
	 */
	ASSERT(nn->optimizer);

	for (unsigned i = 0; i < nn->nlayers; i++) {
		layer_t *l = deque_get(graph->index_layers, i);

		if (l->local_grads) {
			const weights_t *dw = l->local_grads;
			optimizer_update(nn->optimizer, dw, l->weights);
		}
	}
	vpu_sync();
	return 0;
}

static inline int
train_dataset(nn_t *nn)
{
	training_ctx_t *ctx = &nn->training_ctx;
	dataset_batch_t *batch;
	dataset_iter_t iter;

	dataset_iter_reset(ctx->ds, &iter);
	while ((batch = dataset_iter_batch(&iter)) != NULL) {
		if (train_minibatch(nn, batch) != 0) {
			return -1;
		}
		// nn_stats_emit(ctx);
	}
	return 0;
}

int
nn_train_epochs(nn_t *nn, dataset_t *ds)
{
	const nn_spec_t *spec = nn->spec;
	training_ctx_t *ctx = &nn->training_ctx;
	layer_t *input_layer = nn->graph.input;
	int ret = -1;

	ASSERT(nn->volumes_init);
	ASSERT(nn->backprop_init);

	ctx->ds = ds;
	ctx->epoch = 0;
	ctx->loss = 0;

	if (nn->nclasses != dataset_target_count(ds)) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "number of labels/classes in the model and dataset "
		    "mismatch", NULL);
		goto out;
	}
	if (spec->batch_size != dataset_batch_size(ds)) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "NN batch size and dataset batch size mismatch", NULL);
		goto out;
	}
	if (!tensor_eq_dims(dataset_get_dims(ds), &input_layer->input)) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "NN input dimensions and dataset item dimensions "
		    "mismatch", NULL);
		goto out;
	}
	if (!nn->loss_grad) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "there must be a layer with a final (total) loss "
		    "function in training mode", NULL);
		goto out;
	}
	for (unsigned epoch = 0; epoch < spec->epochs; epoch++) {
		if (train_dataset(nn) != 0) {
			goto out;
		}
		ctx->epoch = epoch;
	}
	ret = 0;
out:
	return ret;
}

bool
nn_backprop_enabled(const nn_t *nn)
{
	return nn->backprop_init;
}
