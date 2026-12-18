/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * A tiny framework for the neural networks (NN).  Primarily, convolutional
 * neural networks (CNN) with the main use case being object detection and
 * classification.
 *
 * In this module we abstract the high-level NN API.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdarg.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>

#define _NN_PRIVATE
#include "nn_impl.h"
#include "layerops.h"
#include "layer.h"
#include "storage.h"
#include "vector.h"
#include "utils.h"

static void	nn_fini_volumes(nn_t *);
static void	set_batchsize(nn_t *, unsigned);

__dso_public nn_t *
nn_create(const nn_spec_t *spec)
{
	nn_t *nn;

	if ((nn = calloc(1, sizeof(nn_t))) == NULL) {
		return NULL;
	}
	nn->spec = spec;
	nn->max_batch_size = MAX(spec->batch_size, 1);
	nn->batch_size = nn->max_batch_size;

	/*
	 * Create the computational graph with all the layers setup.
	 */
	nn->graph = layer_graph_load(nn, spec->layers, spec->nlayers,
	    spec->links, spec->nlinks);
	if (!nn->graph.index_layers) {
		free(nn);
		return NULL;
	}
	nn->nlayers = deque_count(nn->graph.index_layers);

	nn->volumes_init = false;
	nn->backprop_init = false;
	return nn;
}

__dso_public void
nn_destroy(nn_t *nn)
{
	nn_fini_volumes(nn);
	layer_graph_destroy(&nn->graph);
	free(nn->errmsg);

	memset(nn, 0, sizeof(nn_t));  // diagnostic
	free(nn);
}

static inline layer_t *
layer_primary_origin(layer_t *l)
{
	return l->nparents ? l->parents[0] : NULL;
}

/*
 * calc_output_shape: calculate the output tensor dimensions.
 *
 * => Only applicable to multi-input layers and if the layer defines
 *    a custom layer_ops_t::calc_shape operation.
 */
static int
calc_output_dims(const layer_t *l, tensor_dims_t *out)
{
	const layer_ops_t *ops = l->ops;
	layer_t **origins = l->parents;
	unsigned edges = l->nparents;
	tensor_dims_t *in_dims;
	int ret;

	ASSERT(ops->calc_shape);
	ASSERT(ops->flags & LI_MULTI_INPUT);

	if (!edges) {
		// Input layer case
		static layer_t *null_origin[] = { NULL };
		ASSERT(l->flags & L_NN_IN);
		origins = null_origin;
		edges = 1;
	}
	ASSERT(edges == 1 || (l->flags & L_MULTI_IN) != 0);

	if ((in_dims = calloc(edges, sizeof(tensor_dims_t))) == NULL) {
		return -1;
	}
	for (unsigned i = 0; i < edges; i++) {
		const layer_t *origin = origins[i];
		const tensor_dims_t *in = origin ?
		    &origin->output->dims : &l->input;

		memcpy(&in_dims[i], in, sizeof(tensor_dims_t));
		ASSERT(!tensor_is_zero(in));
	}
	ret = ops->calc_shape(l->ctx, in_dims, edges, out);
	free(in_dims);
	return ret;
}

/*
 * nn_init_volumes: compute the volumes and allocate the memory.
 *
 * In principle, all memory used by the network layers to feed-forward
 * should be allocated from this function.
 */
static int
nn_init_volumes(nn_t *nn)
{
	layer_t *l, *last_layer;
	layer_iter_t *iter;

	if (nn->volumes_init) {
		return 0;  // already initialized
	}

	/*
	 * Verify the computational graph.
	 */
	iter = layer_iter_create(&nn->graph, NULL, LAYER_ITER_FORW);
	while ((l = layer_iter_next(iter)) != NULL) {
		const layer_ops_t *ops = l->ops;

		/*
		 * Input layers must have input tensor dimensions specified.
		 */
		if ((l->flags & L_NN_IN) != 0 && tensor_is_zero(&l->input)) {
			nn_decl_errx(nn, NN_ERR_INVALID,
			    "missing input dimensions for input layer %s",
			    l->label);
			goto err;
		}

		/*
		 * If the node has multiple inputs, check that the layer
		 * actually supports it.
		 */
		if ((l->flags & L_MULTI_IN) != 0 &&
		    (ops->flags & LI_MULTI_INPUT) == 0) {
			nn_decl_errx(nn, NN_ERR_INVALID,
			    "layer %s does not support aggregation "
			    "(multiple inputs)", l->label);
			goto err;
		}
	}
	layer_iter_destroy(iter);

	app_dbgx("initializing volumes and weights", NULL);

	/*
	 * Allocate the memory for the data and weights.
	 */
	iter = layer_iter_create(&nn->graph, NULL, LAYER_ITER_FORW);
	while ((l = layer_iter_next(iter)) != NULL) {
		const layer_ops_t *ops = l->ops;
		tensor_dims_t *in = &l->input;
		tensor_dims_t out = { 0 };
		const layer_t *origin;

		/* Set the input dimensions for each non-input layer. */
		if ((origin = layer_primary_origin(l)) != NULL) {
			ASSERT(origin->output);
			memcpy(in, &origin->output->dims, sizeof(*in));
		} else {
			ASSERT(l->flags & L_NN_IN);
			ASSERT(!tensor_is_zero(in));
		}
		ASSERT(l->output == NULL);  // guard

		/*
		 * Initialize and calculate the output tensor dimensions.
		 */
		if (ops->init(l->ctx, nn->max_batch_size, in, &out) == -1) {
			goto err;
		}
		if (ops->calc_shape && calc_output_dims(l, &out) == -1) {
			goto err;
		}

		l->output = tensor_create(nn->max_batch_size, &out);
		if (l->output == NULL) {
			goto err;
		}

		/* Calculate the volume of parameters. */
		if (ops->calc_params) {
			weights_spec_t ws = ops->calc_params(l->ctx, in);
			l->weights = weights_create(0, &ws);
		}
	}
	layer_iter_destroy(iter);

	/* Get the last layer and count the number of classes. */
	last_layer = deque_peek_last(nn->graph.out_layers);  // FIXME
	ASSERT(last_layer->output);
	nn->nclasses = tensor_get_ivolume(last_layer->output);
	ASSERT(nn->nclasses > 0);

	// All tensors were just created at full capacity.
	nn->batch_size = nn->max_batch_size;
	nn->volumes_init = true;
	return 0;
err:
	layer_iter_destroy(iter);
	nn_fini_volumes(nn);
	return -1;
}

/*
 * init_downstream_grads: allocate the downstream gradients and associate
 * them with the parent layers, as each edge (branch) can have a different
 * gradient value.
 */
static int
init_downstream_grads(layer_t *l, unsigned batch_size, const tensor_dims_t *in)
{
	unsigned ngrads;

	ASSERT(l->downstream_grads == NULL);
	ASSERT(l->downstream_grad_map == NULL);

	/*
	 * The number of downstream gradients (i.e. the gradients produced
	 * as output of this layer during the backpropagation) equals the
	 * number of parent layers.  If it's an input layer, then allocate
	 * one gradient.
	 */
	ASSERT(l->nparents > 0 || (l->flags & L_NN_IN) != 0);
	ngrads = MAX(l->nparents, 1);

	if ((l->downstream_grads = deque_create(ngrads)) == NULL) {
		return -1;
	}
	for (unsigned i = 0; i < ngrads; i++) {
		/*
		 * Each gradient has the shape of its edge input, i.e. the
		 * output of the parent layer (multi-input layers, such as
		 * concatenation, may have inputs of different shapes).
		 */
		const tensor_dims_t *dims = l->nparents ?
		    &l->parents[i]->output->dims : in;
		tensor_t *grad;

		if ((grad = tensor_create(batch_size, dims)) == NULL) {
			// Note: others will be freed on nn_fini_volumes().
			return -1;
		}
		deque_push(l->downstream_grads, grad);
	}

	// If there is only one (the sole parent/edge), then we are done.
	if (ngrads <= 1) {
		return 0;
	}
	ASSERT(deque_count(l->downstream_grads) == l->nparents);

	/*
	 * Build a map between parent index and the downstream gradient,
	 * so that the parent layers could find their edges i.e. their
	 * gradients to use as an input.
	 */
	if ((l->downstream_grad_map = rhashmap_create(ngrads,
	    RHM_NOCOPY | RHM_NONCRYPTO)) == NULL) {
		return -1;
	}
	for (unsigned i = 0; i < l->nparents; i++) {
		const layer_t *parent = l->parents[i];
		tensor_t *grad = deque_get(l->downstream_grads, i);
		const unsigned *id = &parent->index;

		rhashmap_put(l->downstream_grad_map, id, sizeof(*id), grad);
	}
	return 0;
}

/*
 * nn_init_backprop: allocate gradient tensors for back-propagation.
 * Note: at this point, nn_init_volumes() must have been called.
 */
static int
nn_init_backprop(nn_t *nn)
{
	const nn_spec_t *spec = nn->spec;
	const unsigned batch_size = nn->max_batch_size;
	layer_iter_t *iter;
	layer_t *l;

	ASSERT(nn->volumes_init);
	ASSERT(nn->nlayers > 0);

	if (nn->backprop_init) {
		return 0;  // already initialized
	}

	/*
	 * Setup the optimizer.
	 */
	if (!spec->optimizer) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "optimizer must be specified for training", NULL);
		return -1;
	}
	nn->optimizer = optimizer_create(spec->optimizer);
	if (!nn->optimizer) {
		return -1;
	}

	/*
	 * Backpropagation: allocate the downstream gradient and initialize
	 * the per-layer state of the optimizer.
	 *
	 * Note: downstream gradient ∂L/∂X always has the same shape as the
	 * layer's input X.
	 */
	app_dbgx("initializing gradient volumes", NULL);

	iter = layer_iter_create(&nn->graph, NULL, LAYER_ITER_FORW);
	while ((l = layer_iter_next(iter)) != NULL) {
		const layer_ops_t *ops = l->ops;
		tensor_dims_t *in = &l->input, *out = &l->output->dims;
		weights_spec_t ws;
		unsigned wflags;
		weights_t *w;

		ASSERT(!tensor_is_zero(in));

		// Layer-level initialization (e.g. extra buffers).
		if (ops->init_back_prop && ops->init_back_prop(l->ctx,
		    batch_size, in, out) == -1) {
			goto err;
		}

		// Setup the downstream gradient(s).
		if (init_downstream_grads(l, batch_size, in) == -1) {
			goto err;
		}

		if (l->flags & L_MULTI_OUT) {
			/*
			 * The node output forks: it is a copy gate.
			 *
			 * Allocate a custom upstream gradient buffer that
			 * will used to store the sum of the upstream grads.
			 */
			l->upstream_buf = tensor_create(batch_size, out);
			if (l->upstream_buf == NULL) {
				goto err;
			}
		}

		// Does this layer have learnable parameters i.e. weights?
		if ((w = l->weights) == NULL) {
			ASSERT(!ops->calc_params);
			continue;
		}
		ASSERT(ops->calc_params);

		// Initialize the optimizer state.
		if (optimizer_wstate_init(nn->optimizer, w) == -1) {
			goto err;
		}

		// Allocate the local gradients.
		ws = ops->calc_params(l->ctx, in);
		wflags = (ops->flags & LI_GRADS_ACCBUF) ? W_ACCUM_BUF : 0;
		l->local_grads = weights_create(wflags, &ws);
		if (l->local_grads == NULL) {
			goto err;
		}
	}
	layer_iter_destroy(iter);

	/*
	 * Find the loss layer.  Normally, must be only one layer with
	 * the final/total loss function.
	 *
	 * Create a tensor for the loss gradient.
	 */
	for (unsigned i = 0; i < deque_count(nn->graph.out_layers); i++) {
		l = deque_get(nn->graph.out_layers, i);
		if (!l->ops->compute_loss) {
			continue;
		}
		nn->loss_grad = tensor_create(batch_size, &l->output->dims);
		break;  // XXX
	}

	/*
	 * The gradient tensors were created at full capacity, but the
	 * current batch size may have been reduced before backprop got
	 * initialized.  Ensure they match.
	 */
	set_batchsize(nn, nn->batch_size);

	nn->backprop_init = true;
	return 0;
err:
	// Note: nn_fini_volumes() will release all resources.
	layer_iter_destroy(iter);
	return -1;
}

/*
 * weights_std_init: the standard methods to initialize the weights.
 */
static inline void
weights_std_init(weights_t *wp, weight_init_func_t id,
    const size_t fan_in, const size_t fan_out)
{
	weights_param_t w = weights_get(wp, W_PARAM_WEIGHTS);
	weights_param_t b = weights_get(wp, W_PARAM_BIAS);

	switch (id) {
	case WI_GLOROT_UNIFORM:
		glorot_uniform_init(&w.values, w.size, fan_in, fan_out);
		break;
	case WI_LECUN_NORMAL:
		lecun_normal_init(&w.values, w.size, fan_in, fan_out);
		break;
	case WI_KAIMING_NORMAL:
		he_normal_init(&w.values, w.size, fan_in, fan_out);
		break;
	default:
		vec_init(&w.values, 0, w.size);
	}
	vec_init(&b.values, 0, b.size);
}

/*
 * nn_init_weights: initialize the weights (params) for training.
 */
static int
nn_init_weights(nn_t *nn)
{
	layer_iter_t *iter;
	layer_t *l;

	ASSERT(nn->backprop_init);
	if (nn->weights_init) {
		return 0;  // nothing to do
	}
	app_dbgx("initializing weights for training", NULL);

	iter = layer_iter_create(&nn->graph, NULL, LAYER_ITER_FORW);
	while ((l = layer_iter_next(iter)) != NULL) {
		const tensor_dims_t *in = &l->input;
		const weight_init_t *ws = l->spec->weight_init;
		const layer_ops_t *ops = l->ops;
		weights_t *w;

		ASSERT(!tensor_is_zero(in));
		ASSERT(l->output);

		if ((w = l->weights) == NULL) {
			continue;
		}

		/*
		 * Initialize the weights; preference order:
		 *
		 *	1) Custom function defined by the user.
		 *	2) Function provided by the layer itself.
		 *	3) Standard initialization functions.
		 */
		if (ws && ws->param_init_func) {
			ws->param_init_func(w);
			continue;
		}
		if (ops->init_params) {
			ops->init_params(l->ctx, w);
			continue;
		}
		if (ws) {
			weights_spec_t wspec = ops->calc_params(l->ctx, in);
			size_t fan_in = wspec.fan_in, fan_out = wspec.fan_out;
			weights_std_init(w, ws->param_init, fan_in, fan_out);
			continue;
		}
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "layer %s has no weights initialization set", l->label);
		goto err;
	}
	layer_iter_destroy(iter);
	nn->weights_init = true;
	return 0;
err:
	layer_iter_destroy(iter);
	return -1;
}

/*
 * nn_init: initialize the neural network; computes the volumes and
 * allocates the memory, including for back-propagation if indicated.
 */
__dso_public int
nn_init(nn_t *nn, bool training)
{
	if (nn_init_volumes(nn) == -1) {
		return -1;
	}
	if (training) {
		if (nn_init_backprop(nn) == -1) {
			return -1;
		}
		if (nn_init_weights(nn) == -1) {
			return -1;
		}
	}
	return 0;
}

static void
nn_fini_volumes(nn_t *nn)
{
	/*
	 * Destroy all volumes, weights and gradient buffers.
	 */
	for (unsigned i = 0; i < nn->nlayers; i++) {
		layer_t *l = deque_get(nn->graph.index_layers, i);

		if (l == NULL) {
			continue;
		}
		if (l->output) {
			tensor_destroy(l->output);
			l->output = NULL;
		}
		if (l->weights) {
			optimizer_wstate_destroy(nn->optimizer, l->weights);
			weights_destroy(l->weights);
			l->weights = NULL;
		}
		if (l->local_grads) {
			weights_destroy(l->local_grads);
			l->local_grads = NULL;
		}
		if (l->downstream_grad_map) {
			rhashmap_destroy(l->downstream_grad_map);
			l->downstream_grad_map = NULL;
		}
		if (l->downstream_grads) {
			deque_t *grads = l->downstream_grads;
			tensor_t *grad;

			while ((grad = deque_pop_back(grads)) != NULL) {
				tensor_destroy(grad);
			}
			deque_destroy(l->downstream_grads);
			l->downstream_grads = NULL;
		}
		if (l->upstream_buf) {
			tensor_destroy(l->upstream_buf);
			l->upstream_buf = NULL;
		}
		layer_release_x(l);

		/*
		 * Note: we are not destroying the layer itself yet.
		 * The layers are destroyed in nn_destroy().
		 */
	}
	if (nn->loss_grad) {
		tensor_destroy(nn->loss_grad);
		nn->loss_grad = NULL;
	}
	if (nn->optimizer) {
		optimizer_destroy(nn->optimizer);
		nn->optimizer = NULL;
	}

	nn->volumes_init = false;
	nn->backprop_init = false;
	nn->weights_init = false;
}

/*
 * nn_adj_batchsize: adjust the batch size based on the input tensor.
 * This accommodates:
 *
 *	1) partial batches, where size may change temporarily;
 *	2) evaluations during verification where single items may be used.
 */
static void
set_batchsize(nn_t *nn, unsigned batch_size)
{
	ASSERT(batch_size > 0 && batch_size <= nn->max_batch_size);

	for (unsigned i = 0; i < nn->nlayers; i++) {
		layer_t *l = deque_get(nn->graph.index_layers, i);

		if (l->output) {
			tensor_set_batchsize(l->output, batch_size);
		}
		if (l->upstream_buf) {
			tensor_set_batchsize(l->upstream_buf, batch_size);
		}
		if (l->downstream_grads) {
			const unsigned ngrads = deque_count(l->downstream_grads);

			for (unsigned m = 0; m < ngrads; m++) {
				tensor_t *grad = deque_get(l->downstream_grads, m);
				tensor_set_batchsize(grad, batch_size);
			}
		}
	}
	if (nn->loss_grad) {
		tensor_set_batchsize(nn->loss_grad, batch_size);
	}
	nn->batch_size = batch_size;
}

int
nn_adj_batchsize(nn_t *nn, const tensor_t *in)
{
	const unsigned batch_size = in->batch_size;

	if (nn->batch_size == batch_size) {
		return 0;  // nothing to do
	}
	if (batch_size == 0 || batch_size > nn->max_batch_size) {
		nn_decl_errx(nn, NN_ERR_INVALID, "invalid batch size "
		    "(exceeds the NN configuration)", NULL);
		return -1;
	}
	set_batchsize(nn, batch_size);
	return 0;
}

/*
 * nn_load: load an already trained model.
 */
__dso_public int
nn_load(nn_t *nn, const char *path)
{
	const bool backprop_enabled = nn->backprop_init;

	if (nn->volumes_init) {
		nn_fini_volumes(nn);
		ASSERT(!nn->volumes_init);
	}
	if (nn_init(nn, backprop_enabled) == -1) {
		return -1;
	}
	return weights_load_f(nn, path);
}

/*
 * nn_save: save the model weights to a file.
 */
__dso_public int
nn_save(nn_t *nn, const char *path)
{
	if (!nn->volumes_init || !nn->backprop_init) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "NN is not initialized", NULL);
		return -1;
	}
	return weights_store_f(nn, path);
}

/*
 * maintain_x_ref: acquire a reference on the input tensor, but release
 * the previous reference, if there was one; the reference is normally
 * released on backpropagation or layer destruction.
 *
 * Problem: nn_feed_forward() can take an arbitrary input tensor (X)
 * and some layers may need to access it during the backpropagation.
 * However, it is a user-controlled tensor and it may get destroyed
 * before backpropagation is invoked.
 */
static void
maintain_x_ref(nn_t *nn, layer_t *l, tensor_t *x)
{
	tensor_t *oldx;

	/*
	 * First, acquire the reference, then drop the reference to the
	 * previous tensor.  Keep in mind that it may be the same tensor.
	 */
	if (nn_backprop_enabled(nn) && (l->ops->flags & LI_SAVE_X_REF) != 0) {
		tensor_incref(x);
	} else {
		x = NULL;
	}
	if ((oldx = l->input_x_ref) != NULL) {
		tensor_decref(oldx);
	}
	l->input_x_ref = x;
}

/*
 * nn_feed_forward: pass the given input tensor through the network.
 */
__dso_public int
nn_feed_forward(nn_t *nn, layer_t *input_layer, tensor_t *in)
{
	layer_t *l;
	layer_iter_t *iter;

	if (!nn->volumes_init || nn->nlayers == 0) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "NN is not initialized", NULL);
		return -1;
	}
	if (in->batch_size != nn->batch_size) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "input tensor batch size and NN batch size mismatch",
		    NULL);
		return -1;
	}
	if (!tensor_eq_dims(&in->dims, &input_layer->input)) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "input tensor dimensions and layer input dimensions "
		    "mismatch", NULL);
		return -1;
	}
	if ((input_layer->flags & L_NN_IN) == 0) {
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "forward-feed may start only from an input layer",
		    NULL);
		return -1;
	}

	maintain_x_ref(nn, input_layer, in);

	/*
	 * Notes on multi-edge nodes in the computational graph during
	 * the feed-forward traversal.
	 *
	 * - Multi-output layers (L_MULTI_OUT) are _copy gates_.  That is,
	 *   a copy is passed to each child layer.  Therefore, it is enough
	 *   to populate a single output tensor (layer_t::output) and no
	 *   separate handling of each link (edge) necessary.
	 *
	 * - Multi-input layers (L_MULTI_IN) must support an aggregation
	 *   operation (or, e.g., concatenation).  Forward-propagation is
	 *   therefore invoked for each link (child).  We also indicate
	 *   whether it's the first/last edge.
	 */
	iter = layer_iter_create(&nn->graph, input_layer, LAYER_ITER_FORW);
	while ((l = layer_iter_next(iter)) != NULL) {
		layer_t **origins = l->parents;
		unsigned edges = l->nparents;

		app_dbgx("forward propagation %s", l->label);
		if (!edges) {
			// Input layer case
			static layer_t *null_origin[] = { NULL };
			ASSERT(l->flags & L_NN_IN);
			origins = null_origin;
			edges = 1;
		}
		ASSERT(edges == 1 || (l->flags & L_MULTI_IN) != 0);

		for (unsigned i = 0; i < edges; i++) {
			layer_t *origin = origins[i];

			layer_iter_setedge(iter, origin, i);
			in = origin ? origin->output : in;

			if (l->ops->forw_prop(l->ctx, iter, in,
			    l->output, l->weights)) {
				layer_release_x(input_layer);
				layer_iter_destroy(iter);
				return -1;
			}
		}
#if defined(DEBUG)
		/*
		 * Downstream gradient must have the same shape as X.
		 * unless the layer supports different shapes.
		 */
		if (l->downstream_grads) {
			unsigned ngrads = deque_count(l->downstream_grads);

			for (unsigned i = 0; i < ngrads; i++) {
				const tensor_t *grad =
				    deque_get(l->downstream_grads, i);
				const tensor_t *x = l->nparents ?
				    l->parents[i]->output : in;
				ASSERT(tensor_eq_dims(&grad->dims, &x->dims));
			}
		}
#endif
		vpu_sync();
	}
	layer_iter_destroy(iter);
	return 0;
}

/*
 * nn_run: evaluate the input and get the prediction i.e. pass the tensor
 * through the network and get the classification.
 */
__dso_public int
nn_run(nn_t *nn, tensor_t *in)
{
	layer_t *input_layer = nn->graph.input;

	if (nn_adj_batchsize(nn, in) == -1) {
		return -1;
	}
	return nn_feed_forward(nn, input_layer, in);
}

/*
 * nn_train: run the whole network with backpropagation, computing the
 * overall loss and the NN weights.
 */
__dso_public int
nn_train(nn_t *nn, dataset_t *ds)
{
	if (nn_init(nn, true) == -1) {
		return -1;
	}
	return nn_train_epochs(nn, ds);
}

/*
 * _nn_decl_err: set the NN-level error message and log it.
 * If LOG_EMSG flag is set, then append the system-level error message.
 */
void
_nn_decl_err(nn_t *nn, int level, const char *file, int line,
    const char *func, nn_err_t code, const char *fmt, ...)
{
	const int error = errno;
	char *s = NULL, *msg = NULL;
	va_list ap;

	va_start(ap, fmt);
	(void)vasprintf(&s, fmt, ap);
	va_end(ap);

	_app_log(level, file, line, func, "%s", s);

	if (level & LOG_EMSG) {
		(void)asprintf(&msg, "%s: %s", s, strerror(error));
		free(s);
	} else {
		msg = s;
	}

	free(nn->errmsg);
	nn->errmsg = msg;
	nn->errcode = code;
}

__dso_public nn_err_t
nn_get_error(const nn_t *nn, const char **errmsg)
{
	if (errmsg) {
		*errmsg = nn->errmsg;
	}
	return nn->errcode;
}

__dso_public layer_t *
nn_lookup_layer(nn_t *nn, unsigned i)
{
	deque_t *layers = nn->graph.index_layers;
	return (i < deque_count(layers)) ? deque_get(layers, i) : NULL;
}
