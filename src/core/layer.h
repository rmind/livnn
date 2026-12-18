/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_LAYERS_H_
#define	_LAYERS_H_

#include "tensor.h"
#include "weights.h"
#include "rhashmap.h"
#include "deque.h"

struct layer;
struct layer_iter;

/*
 * Layer interface flags (layer_ops_t::flags).
 */

#define	LI_MULTI_INPUT	(1U << 0)  // accepts multi-inputs
#define	LI_GRADS_ACCBUF	(1U << 1)  // use W_ACCUM_BUF for grads
#define	LI_SAVE_X_REF	(1U << 2)  // save ref to X for backprop

/*
 * Layer operations.  Provided and registered by each available layer.
 */
typedef struct {
	/*
	 * Layer type (must be unique) and flags.
	 */
	const char *	type;
	uint32_t	flags;

	/*
	 * Create/destroy layer context structure/state.
	 */
	void *	(*create)(nn_t *, const layer_spec_t *);
	void	(*destroy)(void *);

	/*
	 * Initialize the layer and provide the output dimensions,
	 * given the input dimensions (called once they are known).
	 *
	 * Note: the batch size passed to init() and init_back_prop() is
	 * the maximum (allocation capacity); the actual batch size may be
	 * smaller and the layers must use the batch_size of the tensors.
	 */
	int	(*init)(void *, unsigned,
	    const tensor_dims_t *, tensor_dims_t *);

	/*
	 * Calculate the output tensor shape (for LI_MULTI_INPUT layers),
	 * given input dimensions of each edge.  This is used when the
	 * output dimensions depend on varying inputs.
	 */
	int	(*calc_shape)(void *, const tensor_dims_t *,
	    unsigned, tensor_dims_t *);  // optional

	/*
	 * Initialize the layer for back-propagation.  This may include
	 * memory allocations needed only for training.  These resources
	 * should be freed in ops->destroy().
	 */
	int	(*init_back_prop)(void *, unsigned,
	    const tensor_dims_t *, tensor_dims_t *);  // optional

	/*
	 * Calculate the weight sizes.  The layer may also provide a
	 * custom initialization function.
	 */
	weights_spec_t (*calc_params)(const void *, const tensor_dims_t *);
	void	(*init_params)(const void *, weights_t *);  // optional

	/*
	 * Feed-forward and back-propagation routines.
	 */
	int	(*forw_prop)(void *, const struct layer_iter *, tensor_t *,
	    tensor_t *, weights_t *);
	int	(*back_prop)(void *, const struct layer_iter *, tensor_t *,
	    tensor_t *, weights_t *);

	/*
	 * Operation to compute the loss.  Optional: only for loss layers.
	 */
	fpnum_t	(*compute_loss)(void *, struct layer *, tensor_t *,
	    const fpnum_t *, tensor_t *);

	/*
	 * Misc.
	 */
	void	(*get_symbolic_descr)(const void *, FILE *);
} layer_ops_t;

/*
 * Layer.
 *
 * Notes on computational graph
 *
 *	Normally, there is only one input layer to start feed-forward,
 *	though there may be extra inputs to some intermediate / "hidden"
 *	layers.  Layers without parents are input layers; they are marked
 *	with the L_NN_IN flag.
 *
 *	Layer without children (a terminal node) is an output layer and
 *	is accordingly marked with L_NN_OUT.  Normally, there is always
 *	only one total loss function, even though it may combine multiple
 *	loss functions.  Therefore, there is always only one layer to start
 *	the backpropagation in the typical models.  However, there may
 *	actually be multiple output layers used for the results.
 *
 * Multi-input layers (aggregations)
 *
 *	A layer with multiple inputs (i.e. multiple parents) needs to
 *	support some form of aggregation.  It is indicated using the
 *	LI_MULTI_INPUT flag (layer_ops_t::flags) and we validate that
 *	on NN initialization.
 *
 *	Each edge between the layer and its parents results in a separate
 *	invocation of the layer_ops_t::forw_prop and layer_ops_t::back_prop
 *	operations.  Such layers may require have extra information about
 *	the current invocation, e.g. the edge layer and whether it is the
 *	first or last edge.  This is provided by the iterator API.
 *
 *	The aggregation operation also defines how the gradients are
 *	calculated and assigned to each input on back-propagation, so
 *	such layers may use layer_iter_getedge() and other layer iterator
 *	API functions to obtain the values from other layers.
 *
 * Multi-output layers (forks)
 *
 *	A layer that forks is a copy gate.  On forward pass, the output
 *	is simply copied to the child layers.  On backpropagation, the
 *	gradients are added together (multivariable chain rule).
 */

#if defined(_NN_PRIVATE)

/*
 * Layer internal flags (layer_t::flags):
 */
#define	L_NN_IN		(1U << 0)	// input layer
#define	L_NN_OUT	(1U << 1)	// output layer (no further links)
#define	L_MULTI_IN	(1U << 2)	// layer has multiple inputs (aggr)
#define	L_MULTI_OUT	(1U << 3)	// multiple outputs (fork / parallel)

struct layer {
	const layer_spec_t *spec;
	const layer_ops_t *ops;
	void *		ctx;
	uint32_t	flags;
	unsigned	index;
	char *		label;

	/*
	 * Input dimensions:
	 * - Needs to be set manually for the input layers (L_NN_IN).
	 * - For other nodes, this gets set upon volume allocation.
	 */
	tensor_dims_t	input;

	/* Output tensor and weights. */
	tensor_t *	output;
	weights_t *	weights;

	/*
	 * Backpropagation: local gradients.
	 */
	weights_t *	local_grads;

	/*
	 * Saved reference to the original input (if LI_SAVE_X_REF flag set).
	 */
	tensor_t *	input_x_ref;

	/*
	 * Upstream gradient buffer.  For backpropagation of multi-output
	 * layers (L_MULTI_OUT), which are copy gates, a separate buffer is
	 * necessary to add the gradients from each edge/origin.
	 *
	 * For the single edge cases, the upstream gradient is just the
	 * downstream gradient of the origin, so this is set to NULL.
	 */
	tensor_t *	upstream_buf;

	/*
	 * Downstream gradients.  Multi-input layers (L_MULTI_IN), during
	 * the backpropagation, produce a separate gradient for each edge.
	 * Therefore, in this case, an array of downstream gradients will
	 * be allocated for this case.  The parent layers also need to find
	 * their own edge, therefore we maintain a map (downstream_grad_map).
	 *
	 * Notes:
	 *
	 * - We cannot just rely on upstream_buf instead because the parent
	 *   layer may be multi-output and use that buffer for aggregation.
	 *
	 * - Invariant: len(downstream_grads) == len(parents) == nparents,
	 *   unless it is L_NN_IN layer.  If L_NN_IN, then downstream_grads
	 *   array will have 1 value.
	 *
	 * - If there is only one downstream gradient, then the map is NULL.
	 */
	deque_t *	downstream_grads;
	rhashmap_t *	downstream_grad_map;

	/* Links (children and parents). */
	unsigned	nlinks;
	unsigned	nparents;

	layer_t **	parents;
	layer_t *	links[];
};

void		layer_release_x(layer_t *);

#endif

tensor_t *	layer_get_x(layer_t *);
weights_t *	layer_get_w(layer_t *);

/*
 * Layer graph loading.
 */

typedef struct {
	layer_t *	input;		// input layer (L_NN_IN)
	deque_t *	index_layers;	// all layers in index order
	deque_t *	ordered_layers;	// all layers in topological order
	deque_t *	out_layers;	// output layer(s) (L_NN_OUT)
} layer_graph_t;

layer_graph_t	layer_graph_load(nn_t *, const layer_spec_t *, size_t,
		    const layer_links_t *, size_t);
void		layer_graph_destroy(layer_graph_t *);

/*
 * Layer iterator.  The typical usage pattern:
 *
 *	layer_iter_t *iter;
 *	layer_t *l;
 *
 *	iter = layer_iter_create(graph, input, LAYER_ITER_FORW);
 *	while ((l = layer_iter_next(iter)) != NULL) {
 *		...
 *	}
 *	layer_iter_destroy(iter);
 */

#define	LAYER_ITER_FORW		0
#define	LAYER_ITER_BACK		1

typedef struct layer_iter layer_iter_t;

layer_iter_t *	layer_iter_create(layer_graph_t *, layer_t *, const unsigned);
layer_t *	layer_iter_next(layer_iter_t *);
void		layer_iter_destroy(layer_iter_t *);

layer_t *	layer_iter_getlayer(const layer_iter_t *);
void		layer_iter_setedge(layer_iter_t *, layer_t *, const unsigned);
layer_t *	layer_iter_getedge(const layer_iter_t *);
layer_t **	layer_iter_getedges(const layer_iter_t *, size_t *);

bool		layer_iter_fanout_begin(const layer_iter_t *);
bool		layer_iter_fanout_end(const layer_iter_t *);
unsigned	layer_iter_fanout_index(const layer_iter_t *);

layer_iter_t *	layer_iter_mock(layer_t *);

/*
 * Layer API.
 */

layer_t *	layer_create(nn_t *, const layer_spec_t *, unsigned,
		    unsigned, unsigned, unsigned);
void		layer_destroy(layer_t *);

int		layer_ops_register(const layer_ops_t *);
const layer_ops_t *layer_ops_lookup(const char *);

void		layer_print_info(FILE *, const layer_t *, tensor_dims_t *);

#endif
