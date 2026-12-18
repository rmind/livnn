/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Layer iterator.
 */

#include <stdlib.h>
#include <string.h>

#define	_NN_PRIVATE
#include "nn.h"
#include "layer.h"
#include "deque.h"
#include "utils.h"

struct layer_iter {
	layer_graph_t *	graph;
	unsigned	direction;
	unsigned	current_index;
	layer_t *	current_layer;

	layer_t *	edge_layer;
	unsigned	edge_idx: 30;
	unsigned	first_edge : 1;
	unsigned	last_edge: 1;
};

/*
 * layer_iter_create: instantiate a new iterator for traversing the
 * computation graph of layers.
 */
layer_iter_t *
layer_iter_create(layer_graph_t *graph, layer_t *input, const unsigned walk)
{
	layer_iter_t *iter;

	if ((iter = calloc(1, sizeof(layer_iter_t))) == NULL) {
		return NULL;
	}
	iter->graph = graph;
	input = input ? input : graph->input;

	iter->direction = walk;
	iter->current_index = (walk == LAYER_ITER_FORW) ?
	    0 : deque_count(graph->ordered_layers) - 1;

	if (input) {
		// FIXME / TODO
	}
	return iter;
}

/*
 * layer_iter_next: traverse the computational graph of nodes (layers).
 *
 * => Starts with the input layer, specified during layer_iter_create().
 * => Returns NULL when there are no more nodes to traverse.
 */
layer_t *
layer_iter_next(layer_iter_t *iter)
{
	deque_t *ordered_layers = iter->graph->ordered_layers;
	const unsigned i = iter->current_index;
	layer_t *l;

	if (i >= deque_count(ordered_layers)) {
		return NULL;
	}
	switch (iter->direction) {
	case LAYER_ITER_FORW:
		iter->current_index++;
		break;
	case LAYER_ITER_BACK:
		iter->current_index--;
		break;
	}
	l = deque_get(ordered_layers, i);
	iter->current_layer = l;

	// Do not leave stale, if layer_iter_setedge() won't be invoked.
	iter->edge_layer = NULL;
	iter->edge_idx = 0;
	iter->first_edge = false;
	iter->last_edge = false;

	return l;
}

layer_t *
layer_iter_getlayer(const layer_iter_t *iter)
{
	return iter->current_layer;
}

/*
 * layer_iter_setedge: set the link (edge) layer information.
 */
void
layer_iter_setedge(layer_iter_t *iter, layer_t *edge_layer, const unsigned i)
{
	const layer_t *l = iter->current_layer;

	iter->edge_idx = i;
	iter->edge_layer = edge_layer;

	iter->first_edge = (i == 0);
	if (l->nparents > 1) {
		iter->last_edge = (i == (l->nparents - 1));
	} else {
		iter->last_edge = true;
	}
}

/*
 * layer_iter_getedge: get the target layer of the edge (branch).
 *
 * => On feed-forward: the origin layer of the current edge being processed.
 * => On backpropagation: the downstream layer of current edge.
 *
 * In both cases, this means the parent layer for the given edge.
 */
layer_t *
layer_iter_getedge(const layer_iter_t *iter)
{
	return iter->edge_layer;
}

layer_t **
layer_iter_getedges(const layer_iter_t *iter, size_t *count)
{
	const layer_t *l = iter->current_layer;
	*count = l->nparents;
	return l->parents;
}

bool
layer_iter_fanout_begin(const layer_iter_t *iter)
{
	return !!iter->first_edge;
}

bool
layer_iter_fanout_end(const layer_iter_t *iter)
{
	return !!iter->last_edge;
}

unsigned
layer_iter_fanout_index(const layer_iter_t *iter)
{
	return iter->edge_idx;
}

/*
 * layer_iter_destroy: release the resources and reset the associated
 * state in each layer.
 */
void
layer_iter_destroy(layer_iter_t *iter)
{
	free(iter);
}

layer_iter_t *
layer_iter_mock(layer_t *l)
{
	layer_iter_t *iter;

	if ((iter = calloc(1, sizeof(layer_iter_t))) == NULL) {
		return NULL;
	}
	iter->current_layer = l;
	return iter;
}
