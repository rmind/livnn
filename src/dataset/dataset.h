/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_LIVNN_DATASET_H_
#define	_LIVNN_DATASET_H_

#include <stdint.h>
#include <stdlib.h>
#include "tensor.h"

#if defined(__cplusplus)
extern "C" {
#endif

typedef struct dataset dataset_t;
typedef struct dataset_batch dataset_batch_t;
typedef uintptr_t dataset_iter_t;

/*
 * Dataset API.
 */

dataset_t *	dataset_create(unsigned, const tensor_dims_t *, unsigned);
void		dataset_destroy(dataset_t *);

const tensor_dims_t *dataset_get_dims(const dataset_t *);
unsigned	dataset_batch_size(const dataset_t *);
unsigned	dataset_batch_target_count(const dataset_t *);
unsigned	dataset_target_count(const dataset_t *);

/*
 * Iteration over the batches.  The typical usage pattern:
 *
 *	dataset_iter_t iter;
 *	dataset_batch_t *batch;
 *
 *	dataset_iter_reset(ds, &iter);
 *	while ((batch = dataset_iter_batch(&iter)) != NULL) {
 *		...
 *	}
 */

void		dataset_iter_reset(dataset_t *, dataset_iter_t *);
dataset_batch_t *dataset_iter_batch(dataset_iter_t *);

tensor_t *	dataset_batch_tensor(const dataset_batch_t *);
const fpnum_t *	dataset_batch_targets(const dataset_batch_t *);
const fpnum_t *	dataset_item_targets(const dataset_t *,
		    const dataset_batch_t *, const unsigned);

/*
 * Dataset building.
 *
 * After the insert, the dataset_complete() function must be called.
 */

typedef enum {
	DS_TARGETS_IDX,
	DS_TARGETS_VEC,
} targets_repr_t;

typedef struct {
	targets_repr_t		repr;
	union {
		/*
		 * The target count is specified for dataset_create().
		 * Constraints:
		 *
		 * - DS_TARGETS_IDX: idndex must not exceed target count.
		 * - DS_TARGETS_VEC: vector size must equal target count.
		 */
		unsigned	idx;
		const fpnum_t *	vec;
	};
} targets_val_t;

#define	DS_DISCARD_LAST		(0x01)	// discard incomplete batch

int	dataset_add_item(dataset_t *, const fpnum_t *,
	    const size_t, const targets_val_t *);
int	dataset_complete(dataset_t *, unsigned);

struct image;

/*
 * Image normalization: per-channel mean and standard deviation of the
 * training dataset, with the pixel values in the [0 .. 1] scale.
 */
typedef struct {
	float	mean[3];
	float	std[3];
} image_norm_t;

int	tensor_consume_image(tensor_t *, unsigned, const struct image *,
	    const image_norm_t *);

#if defined(__cplusplus)
}
#endif

#endif
