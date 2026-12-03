/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_STORAGE_H_
#define	_STORAGE_H_

#include <assert.h>

#define	LIVNN_ABI_VER		1

/*
 * Storage of weights.
 *
 *	+------------------+
 *	| header           |
 *	+------------------+
 *	| spec block 1     |
 *	| ...              |
 *	+------------------+
 *	| weights 1        |
 *	+------------------+
 *	| weights 2        |
 *	+------------------+
 *	| ...              |
 *	+------------------+
 *
 * After the header, there are n (= nblocks) specs blocks, defined as:
 *
 *	| weights size |  bias size  |   aux size   | optimizer state size |
 *	+--------------+-------------+-------------------------------------+
 *	|      8       |      8      |      8       |           8          |
 *
 * The spec blocks are followed by the weights (incl. biases), where size
 * of the weight block corresponds to the total size (weights + bias + aux
 * sizes) specified by the corresponding spec block.  Spec blocks and the
 * weight blocks are in the same order.
 *
 * Warning: weights, bias and aux sizes are in units (elements); optimizer
 * state size is in bytes.
 *
 * CAUTION: All values must be converted to big-endian for storage.
 */

#if defined(_STORAGE_PRIVATE)

#define	LIVNN_W_MARK	"LIVNNW"

typedef struct {
	uint8_t		mark[6];	// LIVNN_W_MARK
	uint8_t		ver;		// ABI version
	uint8_t		reserved1;

	// Data length (in bytes), excluding this header.
	uint64_t	data_len;

	// The number of blocks representing weights.
	uint32_t	nblocks;

	uint32_t	reserved2;
} __attribute__((packed)) weights_hdr_t;

typedef struct {
	// Sizes are in elements rather than bytes.
	uint64_t	w_size;
	uint64_t	b_size;
	uint64_t	a_size;

	// Arbitrary optimizer state (in bytes).
	uint64_t	optim_state_nbytes;
} __attribute__((packed)) block_spec_t;

static_assert(sizeof(weights_hdr_t) % 8 == 0, "alignment guard");
static_assert(offsetof(block_spec_t, optim_state_nbytes) ==
    W_PARAM_COUNT * sizeof(uint64_t));

#endif

int	weights_store(nn_t *, int);
int	weights_load(nn_t *, int);

int	weights_store_f(nn_t *, const char *);
int	weights_load_f(nn_t *, const char *);

#endif
