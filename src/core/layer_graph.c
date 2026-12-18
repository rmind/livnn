/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Layer specification parsing and graph construction.
 *
 * - Specification is a directed acyclic graph (DAG); no loops allowed.
 *
 * - For each node, save links to the child nodes, as well as back-links
 *   to its parent node(s).
 *
 * - Mark the input and output nodes.  Normally, the computational graph
 *   will have only one input and one final output node (in terms of the
 *   feed-forward start and the total loss layer for the backpropagation
 *   starting point).
 */

#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define	_NN_PRIVATE
#include "nn_impl.h"
#include "layer.h"
#include "deque.h"
#include "utils.h"

typedef struct {
	unsigned		index;
	uint32_t		flags;
	const layer_spec_t *	spec;

	deque_t *		links;
	unsigned		pending_origins;
	deque_t *		parents;

	layer_t *		layer;
} graph_node_t;

static graph_node_t *
graph_node_create(unsigned index, const layer_spec_t *spec)
{
	graph_node_t *node = calloc(1, sizeof(graph_node_t));

	node->index = index;
	node->spec = spec;
	node->links = deque_create(0);
	node->parents = deque_create(0);

	return node;
}

static void
graph_node_destroy(graph_node_t *node)
{
	deque_destroy(node->parents);

	deque_destroy(node->links);
	free(node);
}

static inline void
layer_set_link(layer_t *l, const unsigned i, layer_t *link)
{
	ASSERT(i < (l->nlinks + l->nparents));
	ASSERT(l->links[i] == NULL);
	l->links[i] = link;
}

/*
 * graph_load_nodes: create intermediate graph node structures and gather
 * the links from the adjacency list.
 */
static deque_t *
graph_load_nodes(nn_t *nn, const layer_spec_t *specs, size_t s_count,
    const layer_links_t *edges, size_t e_count)
{
	deque_t *nodes;
	graph_node_t *node;

	if ((nodes = deque_create(s_count)) == NULL) {
		return NULL;
	}

	/*
	 * Create intermediate graph node structures for each spec and
	 * create a general list of nodes.
	 *
	 * It has dynamic arrays for child and parent node references.
	 * They will be populated during the resolution of links (edges).
	 */
	for (unsigned i = 0; i < s_count; i++) {
		node = graph_node_create(i, &specs[i]);
		deque_push(nodes, node);
	}

	/*
	 * If NN_SEQUENTIAL, create a link to the next node in sequence.
	 */
	if (nn->spec->flags & NN_SEQUENTIAL) {
		for (unsigned i = 1; i < s_count; i++) {
			graph_node_t *parent = deque_get(nodes, i - 1);
			node = deque_get(nodes, i);
			deque_push(parent->links, node);
			deque_push(node->parents, parent);
			node->pending_origins++;
		}
	}

	/*
	 * Gather the links from the adjacency list.
	 *
	 * Note: the order of the edges determines the order of the parents
	 * (i.e. the inputs of a layer, e.g. for the concatenation).
	 */
	for (unsigned i = 0; i < e_count; i++) {
		const layer_links_t *ll = &edges[i];
		const int *links = ll->links ? ll->links : ll->links4;
		graph_node_t *parent;
		unsigned n = 0;
		int m;

		if (ll->layer >= s_count) {
			nn_decl_errx(nn, NN_ERR_INVALID,
			    "invalid layer %u in the adjacency list",
			    ll->layer, NULL);
			goto out;
		}
		parent = deque_get(nodes, ll->layer);
		while ((m = links[n++]) >= 0) {
			if ((unsigned)m >= deque_count(nodes)) {
				nn_decl_errx(nn, NN_ERR_INVALID,
				    "invalid link %d for the layer %u",
				    m, ll->layer, NULL);
				goto out;
			}
			node = deque_get(nodes, m);
			deque_push(parent->links, node);
			deque_push(node->parents, parent);
			node->pending_origins++;
		}
	}
	if (deque_check_error(nodes, false)) {
		goto out;
	}
	return nodes;
out:
	while ((node = deque_pop_back(nodes)) != NULL) {
		graph_node_destroy(node);
	}
	deque_destroy(nodes);
	return NULL;
}

/*
 * get_topological_order: get the topological order and check for loops.
 */
static deque_t *
get_topological_order(nn_t *nn, deque_t *nodes)
{
	const unsigned node_count = deque_count(nodes);
	deque_t *ordered_nodes = NULL, *entry_nodes = NULL;
	unsigned remaining = 0;
	graph_node_t *node;

	if ((ordered_nodes = deque_create(node_count)) == NULL) {
		goto err;
	}
	if ((entry_nodes = deque_create(node_count)) == NULL) {
		goto err;
	}

	/*
	 * Khan's algorithm.  The 'pending_origins' counter represents the
	 * remaining edges from parents to nodes i.e. the incoming links.
	 *
	 * Note: no parents at the beginning means an input node (L_NN_IN).
	 */

	for (unsigned i = 0; i < node_count; i++) {
		node = deque_get(nodes, i);
		if (node->pending_origins == 0) {
			node->flags |= L_NN_IN;
			deque_push(entry_nodes, node);
		}
		remaining += node->pending_origins;
	}

	while ((node = deque_pop_back(entry_nodes)) != NULL) {
		// A node without incoming edges enters the ordered array.
		deque_push(ordered_nodes, node);

		/*
		 * Decrement the counter indicating that this particular
		 * edge in the graph has been processed.  Check whether the
		 * child has other parents.  If not, then it moves to the
		 * list of entry nodes.
		 */
		for (unsigned i = 0; i < deque_count(node->links); i++) {
			graph_node_t *child = deque_get(node->links, i);

			ASSERT(remaining > 0);
			ASSERT(child->pending_origins > 0);

			if (--child->pending_origins == 0) {
				deque_push(entry_nodes, child);
			}
			remaining--;
		}
	}
	if (remaining) {
		for (unsigned i = 0; i < node_count; i++) {
			node = deque_get(nodes, i);
			if (node->pending_origins) {
				break;
			}
		}
		nn_decl_errx(nn, NN_ERR_INVALID,
		    "cycle involving node at index %d in the NN "
		    "computational graph", node ? (int)node->index : -1, NULL);
		goto err;
	}
	ASSERT(!deque_check_error(entry_nodes, false));
	ASSERT(!deque_check_error(ordered_nodes, false));
	ASSERT(deque_count(ordered_nodes) == node_count);

	deque_destroy(entry_nodes);
	return ordered_nodes;
err:
	if (entry_nodes)
		deque_destroy(entry_nodes);
	if (ordered_nodes)
		deque_destroy(ordered_nodes);
	return NULL;
}

/*
 * layer_graph_load: given the layer specification (nodes) and links (edges),
 * produce a graph representation of the layers.
 *
 * => On error, returns a zeroed layer_graph_t structure, i.e. with
 *    `index_layers' set to NULL.
 */
layer_graph_t
layer_graph_load(nn_t *nn, const layer_spec_t *specs, size_t s_count,
    const layer_links_t *edges, size_t e_count)
{
	layer_graph_t graph;
	deque_t *nodes = NULL, *ordered_nodes = NULL;
	bool error = false;

	// Init
	memset(&graph, 0, sizeof(layer_graph_t));
	graph.index_layers = deque_create(s_count);
	graph.ordered_layers = deque_create(s_count);
	graph.out_layers = deque_create(0);

	// Load the nodes and adjacency lists.
	nodes = graph_load_nodes(nn, specs, s_count, edges, e_count);
	if (nodes == NULL) {
		goto out;
	}

	// Topologically sort the nodes.
	if ((ordered_nodes = get_topological_order(nn, nodes)) == NULL) {
		error = true;
		goto out;
	}
	ASSERT(deque_count(ordered_nodes) == deque_count(nodes));

	/*
	 * Create the layers from the intermediate graph nodes.
	 */
	for (unsigned i = 0; i < deque_count(nodes); i++) {
		graph_node_t *node = deque_get(nodes, i);
		const unsigned nlinks = deque_count(node->links);
		const unsigned nparents = deque_count(node->parents);
		layer_t *l;

		node->flags |= (nparents > 1) ? L_MULTI_IN : 0;
		node->flags |= (nlinks > 1) ? L_MULTI_OUT : 0;
		node->flags |= (nlinks == 0) ? L_NN_OUT : 0;

		l = layer_create(nn, node->spec,
		    node->flags, i, nlinks, nparents);
		if (l == NULL) {
			// Note: the error message will be set.
			error = true;
			goto out;
		}
		node->layer = l;

		if (node->flags & L_NN_OUT) {
			deque_push(graph.out_layers, l);
		}
		deque_push(graph.index_layers, l);
	}

	/*
	 * Populate the layer links.
	 */
	for (unsigned i = 0; i < deque_count(nodes); i++) {
		graph_node_t *node = deque_get(nodes, i);
		layer_t *l = node->layer;
		graph_node_t *link_node;
		unsigned slot = 0;

		/*
		 * Children and parents, both in the order of the edges
		 * as specified by the adjacency lists.
		 */
		for (unsigned j = 0; j < deque_count(node->links); j++) {
			link_node = deque_get(node->links, j);
			layer_set_link(l, slot++, link_node->layer);
		}
		for (unsigned j = 0; j < deque_count(node->parents); j++) {
			link_node = deque_get(node->parents, j);
			layer_set_link(l, slot++, link_node->layer);
		}

		/*
		 * Now that all layers are actually created, populate the
		 * ordered layer array from the ordered node array.
		 */
		node = deque_get(ordered_nodes, i);
		deque_push(graph.ordered_layers, node->layer);
	}
out:
	/*
	 * Free the temporary resources.
	 */
	if (ordered_nodes) {
		deque_destroy(ordered_nodes);
	}
	if (nodes) {
		graph_node_t *node;

		while ((node = deque_pop_back(nodes)) != NULL) {
			graph_node_destroy(node);
		}
		deque_destroy(nodes);
	}

	/*
	 * On error: free the layer lists.  Just return a zeroed structure
	 * to indicate an error to the caller.
	 */
	if (error) {
		layer_graph_destroy(&graph);
		return (layer_graph_t){ 0 };
	}

	graph.input = deque_count(graph.ordered_layers) ?
	    deque_get(graph.ordered_layers, 0) : NULL;
	return graph;
}

void
layer_graph_destroy(layer_graph_t *graph)
{
	if (graph->index_layers) {
		layer_t *l;

		while ((l = deque_pop_back(graph->index_layers)) != NULL) {
			layer_destroy(l);
		}
		deque_destroy(graph->index_layers);
	}
	if (graph->ordered_layers) {
		deque_destroy(graph->ordered_layers);
	}
	if (graph->out_layers) {
		deque_destroy(graph->out_layers);
	}
	memset(graph, 0, sizeof(layer_graph_t));
}
