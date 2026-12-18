/*
 * Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Concatenation layer.
 *
 * Currently, concatenates along the channels / filters.
 */

#include <stdio.h>
#include <string.h>

#include "nn_impl.h"
#include "layer.h"
#include "vector.h"
#include "tensor.h"
#include "utils.h"

typedef struct {
	unsigned *	offsets;
} concat_layer_t;

static void *
concat_create(nn_t *, const layer_spec_t *)
{
	concat_layer_t *layer;

	if ((layer = calloc(1, sizeof(concat_layer_t))) == NULL) {
		return NULL;
	}
	return layer;
}

static void
concat_destroy(void *ctx)
{
	concat_layer_t *layer = ctx;
	free(layer->offsets);
	free(layer);
}

static int
concat_init(void *, unsigned, const tensor_dims_t *, tensor_dims_t *)
{
	return 0;
}

static int
concat_calc_shape(void *ctx, const tensor_dims_t *input_dims,
    unsigned edges, tensor_dims_t *out)
{
	concat_layer_t *layer = ctx;
	size_t c, n;

	/* Initial output dimensions. */
	ASSERT(edges > 0);
	*out = input_dims[0];

	/*
	 * Validate all but target dimension sizes are the same.
	 */
	for (unsigned i = 1; i < edges; i++) {
		const tensor_dims_t *dims = &input_dims[i];

		if (dims->height != out->height || dims->width != out->width) {
			return -1;
		}
	}

	/*
	 * Determine each layer's offset within the batch item.
	 * Sum across the dimension to get the total output size.
	 */
	if ((layer->offsets = calloc(edges, sizeof(unsigned))) == NULL) {
		return -1;
	}
	c = n = 0;
	for (unsigned i = 0; i < edges; i++) {
		const tensor_dims_t *dims = &input_dims[i];

		layer->offsets[i] = n;
		c += dims->nchan;
		n += dims->nchan * dims->height * dims->width;
	}
	out->nchan = c;
	return 0;
}

__hot_func static int
concat_forward(void *ctx, const layer_iter_t *iter,
    tensor_t *in, tensor_t *out, weights_t *)
{
	const concat_layer_t *layer = ctx;
	const size_t len = tensor_get_ivolume(in);
	const unsigned current_edge = layer_iter_fanout_index(iter);
	const size_t off = layer->offsets[current_edge];

	for (unsigned item = 0; item < in->batch_size; item++) {
		const vpu_addr_t v_in = tensor_get_item(in, item);
		vpu_addr_t v_out_item = tensor_get_item(out, item);
		vpu_addr_t v_out = vpu_mem_addr_at(&v_out_item, off);
		vec_copy(&v_in, &v_out, len);
	}
	return 0;
}

static int
concat_backprop(void *ctx, const layer_iter_t *iter,
    tensor_t *upstream_grad, tensor_t *downstream_grad, weights_t *)
{
	const concat_layer_t *layer = ctx;
	const size_t len = tensor_get_ivolume(downstream_grad);
	const unsigned current_edge = layer_iter_fanout_index(iter);
	const size_t off = layer->offsets[current_edge];

	/*
	 * Each edge gets the same size slice as during the forward pass.
	 */
	for (unsigned item = 0; item < upstream_grad->batch_size; item++) {
		vpu_addr_t v_out = tensor_get_item(downstream_grad, item);
		vpu_addr_t v_in_item = tensor_get_item(upstream_grad, item);
		vpu_addr_t v_in = vpu_mem_addr_at(&v_in_item, off);
		vec_copy(&v_in, &v_out, len);
	}
	return 0;
}

static void __constructor
concat_layer_register(void)
{
	static const layer_ops_t ops = {
		.type = "concat",
		.flags = LI_MULTI_INPUT,
		.create = concat_create,
		.destroy = concat_destroy,
		.init = concat_init,
		.calc_shape = concat_calc_shape,
		.forw_prop = concat_forward,
		.back_prop = concat_backprop,
	};
	layer_ops_register(&ops);
}
