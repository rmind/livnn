/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

#define	_NN_PRIVATE
#define	_STORAGE_PRIVATE
#include "nn_impl.h"
#include "storage.h"
#include "deque.h"
#include "utils.h"

typedef struct {
	nn_t *		nn;
	int		fd;
	deque_t *	weights;
} weights_writer_t;

static void
weights_writer_destroy(weights_writer_t *ctx)
{
	if (ctx->weights) {
		deque_destroy(ctx->weights);
	}
	free(ctx);
}

static weights_writer_t *
weights_writer_create(nn_t *nn, int fd)
{
	weights_writer_t *ctx;

	if ((ctx = calloc(1, sizeof(weights_writer_t))) == NULL) {
		return NULL;
	}
	if ((ctx->weights = deque_create(0)) == NULL) {
		free(ctx);
		return NULL;
	}
	ctx->nn = nn;
	ctx->fd = fd;

	return ctx;
}

static int
write_header(weights_writer_t *ctx, size_t total_nbytes, unsigned nblocks)
{
	weights_hdr_t hdr;
	size_t blocks_len;

	memset(&hdr, 0, sizeof(weights_hdr_t));
	memcpy(hdr.mark, LIVNN_W_MARK, sizeof(hdr.mark));
	hdr.ver = LIVNN_ABI_VER;

	blocks_len = nblocks * sizeof(block_spec_t);
	hdr.data_len = htobe64(blocks_len + total_nbytes);
	hdr.nblocks = htobe32(nblocks);

	return fs_write(ctx->fd, &hdr, sizeof(weights_hdr_t));
}

static inline int
write_block_spec(const weights_writer_t *ctx, weights_t *wp)
{
	const weights_param_t w = weights_get(wp, W_PARAM_WEIGHTS);
	const weights_param_t b = weights_get(wp, W_PARAM_BIAS);
	const weights_param_t a = weights_get(wp, W_PARAM_AUX);
	size_t ws_nbytes = optimizer_wstate_nbytes(ctx->nn->optimizer, wp);

	const block_spec_t spec = {
		.w_size = htobe64(w.size),
		.b_size = htobe64(b.size),
		.a_size = htobe64(a.size),
		.optim_state_nbytes = htobe64(ws_nbytes),
	};
	return fs_write(ctx->fd, &spec, sizeof(spec));
}

static inline size_t
get_w_block_size(const weights_writer_t *ctx, weights_t *wp)
{
	const size_t weights_nbytes = weights_total_size(wp) * sizeof(float);
	size_t os_nbytes = optimizer_wstate_nbytes(ctx->nn->optimizer, wp);
	return weights_nbytes + os_nbytes;
}

static inline int
write_w_block(const weights_writer_t *ctx, weights_t *wp)
{
	const size_t weights_nbytes = weights_total_size(wp) * sizeof(float);
	size_t off, os_nbytes;
	float *buf;

	/*
	 * Allocate a separate buffer and cast each value to float,
	 * to support the possibility of fpnum_t being different precision.
	 */
	if ((buf = malloc(weights_nbytes)) == NULL) {
		return -1;
	}
	off = 0;
	for (unsigned pid = 0; pid < W_PARAM_COUNT; pid++) {
		weights_param_t p = weights_get(wp, pid);
		fpnum_t *vals;

		// Note: the parameter might be unused (size = 0).
		if (p.size == 0) {
			continue;
		}
		vals = vpu_mem_map(&p.values, VPU_RDONLY);
		for (size_t i = 0; i < p.size; i++) {
			buf[off++] = (float)vals[i];
		}
		vpu_mem_unmap(&p.values, vals);
	}
	ASSERT((off * sizeof(float)) == weights_nbytes);

	if (fs_write(ctx->fd, buf, weights_nbytes) == -1) {
		free(buf);
		return -1;
	}
	free(buf);

	/*
	 * Write the optimizer state (if any).
	 */
	os_nbytes = optimizer_wstate_nbytes(ctx->nn->optimizer, wp);
	if (os_nbytes) {
		void *optim_state;

		if ((optim_state = optimizer_wstate_export(
		    ctx->nn->optimizer, wp)) == NULL) {
			return -1;
		}
		if (fs_write(ctx->fd, optim_state, os_nbytes) == -1) {
			free(optim_state);
			return -1;
		}
		free(optim_state);
	}
	ASSERT(get_w_block_size(ctx, wp) == (weights_nbytes + os_nbytes));
	return 0;
}

/*
 * weights_store: take the NN and write its weights into a file descriptor.
 */
int
weights_store(nn_t *nn, int fd)
{
	size_t nbytes = 0, nblocks = 0;
	weights_writer_t *ctx;
	weights_t *w;

	if (!nn->optimizer) {
		nn_decl_errx(nn, NN_ERR_FATAL,
		    "missing optimizer, weight storing is supported only "
		    "in training mode", NULL);
		return -1;
	}
	vpu_sync();  // just in case

	if ((ctx = weights_writer_create(nn, fd)) == NULL) {
		return -1;
	}

	/*
	 * Count the number of blocks and data length.
	 * Write the header.
	 */
	for (unsigned i = 0; i < nn->nlayers; i++) {
		layer_t *l = deque_get(nn->graph.index_layers, i);

		if ((w = l->weights) == NULL) {
			continue;
		}
		if (deque_push(ctx->weights, w) == -1) {
			goto err;
		}
		nbytes += get_w_block_size(ctx, w);
		nblocks++;
	}
	if (write_header(ctx, nbytes, nblocks) == -1) {
		goto err;
	}

	/*
	 * Write the block specs.
	 */
	for (unsigned i = 0; i < deque_count(ctx->weights); i++) {
		w = deque_get(ctx->weights, i);
		if (write_block_spec(ctx, w) == -1) {
			goto err;
		}
	}

	/*
	 * Write the actual weight blocks.
	 */
	for (unsigned i = 0; i < deque_count(ctx->weights); i++) {
		w = deque_get(ctx->weights, i);
		if (write_w_block(ctx, w) == -1) {
			goto err;
		}
	}
	weights_writer_destroy(ctx);
	return 0;
err:
	nn_decl_err(nn, NN_ERR_SYSTEM, "%s: I/O error", __func__);
	weights_writer_destroy(ctx);
	return -1;
}

int
weights_store_f(nn_t *nn, const char *path)
{
	int fd, ret;

	fd = open(path, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
	if (fd == -1) {
		nn_decl_err(nn, NN_ERR_SYSTEM,
		    "could not open file for writing at `%s'", path);
		return -1;
	}
	ret = weights_store(nn, fd);
	(void)fsync(fd);
	close(fd);
	return ret;
}
