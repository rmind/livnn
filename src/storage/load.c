/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <sys/types.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/stat.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

#define	_NN_PRIVATE
#define	_STORAGE_PRIVATE
#include "nn_impl.h"
#include "deque.h"
#include "storage.h"
#include "utils.h"

typedef struct {
	nn_t *		nn;
	void *		baseptr;
	size_t		file_len;
	unsigned	nblocks;
	deque_t *	weights;
} weights_reader_t;

static void
weights_reader_destroy(weights_reader_t *ctx)
{
	if (ctx->weights) {
		deque_destroy(ctx->weights);
	}
	if (ctx->baseptr) {
		munmap(ctx->baseptr, ctx->file_len);
	}
	free(ctx);
}

/*
 * weights_reader_create: memory-map the weights file for reading.
 */
static weights_reader_t *
weights_reader_create(nn_t *nn, int fd)
{
	weights_reader_t *ctx;
	struct stat st;

	if ((ctx = calloc(1, sizeof(weights_reader_t))) == NULL) {
		goto err;
	}
	ctx->nn = nn;

	if ((ctx->weights = deque_create(0)) == NULL) {
		goto err;
	}

	if (fstat(fd, &st) == -1) {
		goto err;
	}
	if (st.st_size <= 0 || (size_t)st.st_size < sizeof(weights_hdr_t)) {
		goto err;
	}
	ctx->file_len = st.st_size;

	ctx->baseptr = mmap(NULL, ctx->file_len, PROT_READ,
	    MAP_PRIVATE | MAP_FILE, fd, 0);
	if (ctx->baseptr == MAP_FAILED) {
		goto err;
	}
	return ctx;
err:
	weights_reader_destroy(ctx);
	return NULL;
}

static int
weights_file_verify(weights_reader_t *ctx)
{
	const weights_hdr_t *hdr = ctx->baseptr;
	size_t data_len, blocks_len;

	/*
	 * Verify the mark and ABI version.
	 */
	if (memcmp(hdr->mark, LIVNN_W_MARK, sizeof(hdr->mark)) != 0) {
		nn_decl_errx(ctx->nn, NN_ERR_FATAL, "the file format "
		    "does not appear to be a weights file", NULL);
		return -1;
	}
	if (hdr->ver != LIVNN_ABI_VER) {
		nn_decl_errx(ctx->nn, NN_ERR_FATAL,
		    "incompatible application version", NULL);
		return -1;
	}

	/*
	 * Verify the total file length.
	 */
	data_len = be64toh(hdr->data_len);
	if (data_len != (ctx->file_len - sizeof(weights_hdr_t))) {
		goto err;
	}

	/*
	 * Verify that the nblocks is not out of bounds.
	 */
	blocks_len = be32toh(hdr->nblocks) * sizeof(block_spec_t);
	if (blocks_len > data_len) {
		goto err;
	}
	return 0;
err:
	nn_decl_errx(ctx->nn, NN_ERR_FATAL, "corrupted weights file", NULL);
	return -1;
}

/*
 * get_wparam_len: get the size of weights from the on-disk block spec,
 * given the block and parameter IDs.
 *
 * => In units / elements.
 */
static inline ssize_t
get_wparam_len(const weights_reader_t *ctx, const unsigned i, weights_id_t p)
{
	const weights_hdr_t *hdr = ctx->baseptr;
	const block_spec_t *base_block_spec = (const void *)(hdr + 1);
	const uint64_t *p_sizes = (const void *)(base_block_spec + i);
	return (i < ctx->nblocks) ? (ssize_t)be64toh(p_sizes[p]) : -1;
}

/*
 * get_optim_state_nbytes: get the optimizer state size (in bytes) from
 * the on-disk block spec, given the block ID.
 *
 * => In bytes;
 */
static inline ssize_t
get_optim_state_nbytes(const weights_reader_t *ctx, const unsigned i)
{
	const weights_hdr_t *hdr = ctx->baseptr;
	const block_spec_t *base_block_spec = (const void *)(hdr + 1);
	const block_spec_t *block_spec = (const void *)(base_block_spec + i);
	return (i < ctx->nblocks) ?
	    (ssize_t)be64toh(block_spec->optim_state_nbytes) : -1;
}

/*
 * get_w_block_size: get the total on-disk size of all parameters and
 * the optimizer state.
 *
 * => In bytes.
 */
static size_t
get_w_block_size(const weights_reader_t *ctx, const unsigned i)
{
	size_t total_nbytes = 0;

	ASSERT(i < ctx->nblocks);

	for (unsigned p = 0; p < W_PARAM_COUNT; p++) {
		size_t nbytes = get_wparam_len(ctx, i, p);
		total_nbytes += nbytes * sizeof(float);
	}
	total_nbytes += get_optim_state_nbytes(ctx, i);

	return total_nbytes;
}

/*
 * get_expected_w_block_size: the total expected size of all parameters
 * and the optimizer state for the specified network.
 */
static size_t
get_expected_w_block_size(nn_t *nn, weights_t *wp)
{
	const size_t weights_nbytes = weights_total_size(wp) * sizeof(float);
	size_t os_nbytes = optimizer_wstate_nbytes(nn->optimizer, wp);
	return weights_nbytes + os_nbytes;
}

static int
load_blockpoints(weights_reader_t *ctx)
{
	const weights_hdr_t *hdr = ctx->baseptr;
	size_t blk_off, blocks_len, data_len;
	uintptr_t weights_baseptr;

	/*
	 * Save the number of blocks.
	 */
	ctx->nblocks = be32toh(hdr->nblocks);

	/*
	 * Get the pointer to the first (base) block of weights.
	 */
	blocks_len = ctx->nblocks * sizeof(block_spec_t);
	weights_baseptr = (uintptr_t)hdr + sizeof(weights_hdr_t) + blocks_len;
	blk_off = 0;

	/*
	 * Save the pointers to the start of the weights (the data section)
	 * for each block.
	 */
	for (unsigned i = 0; i < ctx->nblocks; i++) {
		float *wp = (void *)(weights_baseptr + blk_off);

		if (deque_push(ctx->weights, wp) == -1) {
			return -1;
		}
		blk_off += get_w_block_size(ctx, i);
	}
	data_len = blocks_len + blk_off;
	if (be64toh(hdr->data_len) != data_len) {
		nn_decl_errx(ctx->nn, NN_ERR_FATAL,
		    "corrupted weights file", NULL);
		return -1;
	}
	return 0;
}

static int
load_weights(const weights_reader_t *ctx, const unsigned blk, weights_t *wp)
{
	const float *buf = deque_get(ctx->weights, blk);
	const size_t w_block_size = get_w_block_size(ctx, blk);
	size_t os_nbytes, off;

	off = 0;
	for (unsigned pid = 0; pid < W_PARAM_COUNT; pid++) {
		const size_t p_size = get_wparam_len(ctx, blk, pid);
		weights_param_t p = weights_get(wp, pid);
		fpnum_t *vals;

		/*
		 * Verify that parameter/weight sizes match.
		 */
		if (p_size != p.size) {
			nn_decl_errx(ctx->nn, NN_ERR_FATAL,
			    "the parameter sizes in the weights file and "
			    "the NN specification mismatch", NULL);
			return -1;
		}

		// Note: the parameter might be unused (size = 0).
		if (p.size == 0) {
			continue;
		}

		/*
		 * Load the values, from float to fpnum_t.  Note: we support
		 * the possibility of fpnum_t being different precision.
		 */
		if ((vals = vpu_mem_map(&p.values, VPU_WRONLY)) == NULL) {
			nn_decl_errx(ctx->nn, NN_ERR_FATAL,
			    "could not memory-map the weights for writing "
			    "(no device support?)", NULL);
			return -1;
		}
		for (size_t i = 0; i < p.size; i++) {
			vals[i] = (fpnum_t)buf[off++];
		}
		vpu_mem_unmap(&p.values, vals);
	}

	/*
	 * Verify and load the optimizer state (for the parameter set)
	 */
	os_nbytes = optimizer_wstate_nbytes(ctx->nn->optimizer, wp);
	if (os_nbytes != (size_t)get_optim_state_nbytes(ctx, blk)) {
		nn_decl_errx(ctx->nn, NN_ERR_FATAL,
		    "the on-disk optimizer state size mismatches the "
		    "optimizer configured for the NN", NULL);
		return -1;
	}
	ASSERT((w_block_size - os_nbytes) == (off * sizeof(float)));
	if (os_nbytes) {
		const void *state = &buf[off];
		optimizer_wstate_import(ctx->nn->optimizer, wp, state);
	}

	/*
	 * An extra diagnostic guard.
	 */
	if (w_block_size != get_expected_w_block_size(ctx->nn, wp)) {
		nn_decl_errx(ctx->nn, NN_ERR_FATAL,
		    "the weights block size (index %u) and the NN "
		    "specification mismatch", blk, NULL);
		return -1;
	}
	return 0;
}

/*
 * weights_load: load the weights from the file descriptor into NN.
 */
int
weights_load(nn_t *nn, int fd)
{
	weights_reader_t *ctx;
	unsigned blk;
	int ret = -1;

	if (!nn->optimizer) {
		// TODO: Allow loading without optimizer state
		nn_decl_errx(nn, NN_ERR_FATAL,
		    "missing optimizer, weight loading is supported only "
		    "in training mode", NULL);
		return -1;
	}

	if ((ctx = weights_reader_create(nn, fd)) == NULL) {
		return ret;
	}
	if (weights_file_verify(ctx) == -1 || load_blockpoints(ctx) == -1) {
		goto err;
	}

	blk = 0;
	for (unsigned i = 0; i < nn->nlayers; i++) {
		layer_t *l = deque_get(nn->graph.index_layers, i);
		weights_t *w;

		if ((w = l->weights) == NULL) {
			continue;
		}
		if (blk >= ctx->nblocks) {
			nn_decl_errx(nn, NN_ERR_FATAL,
			    "the number of layers in the weights file and "
			    "the NN specification mismatch", NULL);
			goto err;
		}
		if (load_weights(ctx, blk++, w) == -1) {
			goto err;
		}
	}
	vpu_sync();
	ret = 0;
err:
	weights_reader_destroy(ctx);
	return ret;
}

int
weights_load_f(nn_t *nn, const char *path)
{
	int fd, ret;

	if ((fd = open(path, O_RDONLY | O_CLOEXEC)) == -1) {
		nn_decl_err(nn, NN_ERR_SYSTEM,
		    "could not open file for reading at `%s'", path);
		return -1;
	}
	ret = weights_load(nn, fd);
	close(fd);
	return ret;
}
