/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "tensor_impl.h"
#include "vpu.h"
#include "utils.h"

/*
 * Dataset batch:
 *
 * - Tensor (with a minibatch).
 * - Targets represented as a vector.
 *
 * The target index (DS_TARGETS_IDX) may be specified as an alternative
 * to the whole target vector (DS_TARGETS_VEC) when adding a batch item.
 * In such case, the index will, internally, be converted to a vector.
 * For example, if there are 4 targets/classes, then the target index 2
 * is equivalent to the following target vector:
 *
 *	{ 0.0, 0.0, 1.0, 0.0 }
 */
struct dataset_batch {
	struct dataset_batch *next;
	tensor_t *	tensor;
	fpnum_t		targets[];
};

struct dataset {
	tensor_dims_t	dims;
	unsigned	batch_size;
	unsigned	target_count;

	/* Items list (head & tail). */
	dataset_batch_t *batches_head;
	dataset_batch_t *batches_tail;
	unsigned	nbatches;

	/* State for dataset building. */
	dataset_batch_t *pending_batch;
	unsigned	pending_item;
};

/*
 * dataset_create: create a new dataset, based on the provided parameters.
 *
 * => Batch size, so that a single tensor would represent a mini-batch.
 * => Dimensions of a single data item, e.g. an image.
 * => Target count (the number of labels/classes).
 */
__dso_public dataset_t *
dataset_create(unsigned batch_size, const tensor_dims_t *dims,
    unsigned target_count)
{
	dataset_t *ds;

	ASSERT(batch_size > 0);
	ASSERT(target_count > 0);

	if ((ds = calloc(1, sizeof(dataset_t))) == NULL) {
		return NULL;
	}
	ds->batch_size = batch_size;
	memcpy(&ds->dims, dims, sizeof(tensor_dims_t));
	ds->target_count = target_count;

	return ds;
}

__dso_public void
dataset_destroy(dataset_t *ds)
{
	dataset_batch_t *batch = ds->batches_head;

	dataset_finish(ds, DS_DISCARD_LAST);
	while (batch) {
		dataset_batch_t *next = batch->next;

		tensor_destroy(batch->tensor);
		free(batch);
		batch = next;
	}
	free(ds);
}

const tensor_dims_t *
dataset_get_dims(const dataset_t *ds)
{
	return &ds->dims;
}

unsigned
dataset_batch_size(const dataset_t *ds)
{
	return ds->batch_size;
}

unsigned
dataset_target_count(const dataset_t *ds)
{
	return ds->target_count;
}

unsigned
dataset_batch_target_count(const dataset_t *ds)
{
	return ds->batch_size * ds->target_count;
}

/*
 * dataset_iter_reset: set the iterator to the start.
 */
void
dataset_iter_reset(dataset_t *ds, dataset_iter_t *iter)
{
	*iter = (uintptr_t)ds->batches_head;
}

/*
 * dataset_iter_batch: get the current batch and advance the iterator.
 */
dataset_batch_t *
dataset_iter_batch(dataset_iter_t *iter)
{
	dataset_batch_t *batch;

	if ((batch = (void *)*iter) != NULL) {
		*iter = (uintptr_t)batch->next;
	}
	return batch;
}

/*
 * Interface to build the dataset.
 */

void
dataset_begin(dataset_t *ds __unused)
{
	ASSERT(ds->pending_batch == NULL);
	ASSERT(ds->pending_item == 0);
}

static inline dataset_batch_t *
dataset_prepare_batch(dataset_t *ds)
{
	const unsigned batch_size = ds->batch_size;
	dataset_batch_t *batch;

	/*
	 * Allocate a new dataset batch, if there isn't one already.
	 */
	if ((batch = ds->pending_batch) == NULL) {
		const size_t nitems = ds->batch_size * ds->target_count;
		size_t item_size = offsetof(dataset_batch_t, targets[nitems]);

		if ((batch = calloc(1, item_size)) == NULL) {
			return NULL;
		}
		ds->pending_batch = batch;
	}

	/*
	 * Allocate a new tensor, if there isn't any pending.
	 */
	if (!batch->tensor) {
		tensor_t *t = tensor_create(batch_size, &ds->dims);
		if (t == NULL) {
			return NULL;
		}
		batch->tensor = t;
	}
	return batch;
}

static inline void
dataset_insert_batch(dataset_t *ds, dataset_batch_t *batch)
{
	batch->next = NULL;

	if (ds->batches_tail) {
		ASSERT(ds->batches_head != NULL);
		ds->batches_tail->next = batch;
	} else {
		ASSERT(ds->batches_head == NULL);
		ds->batches_head = batch;
	}
	ds->batches_tail = batch;
	ds->nbatches++;
}

__dso_public void
dataset_finish(dataset_t *ds, unsigned flags)
{
	dataset_batch_t *batch = ds->pending_batch;

	/*
	 * Remainder of the data: push a tensor with a different batch
	 * unless we are discarding incomplete last batch.
	 */
	if (ds->pending_item && (flags & DS_DISCARD_LAST) == 0) {
		tensor_t *t, *old_t = batch->tensor;

		t = tensor_create(ds->pending_item, &ds->dims);
		tensor_copy_from(t, old_t);
		batch->tensor = t;
		tensor_destroy(old_t);

		dataset_insert_batch(ds, batch);
		batch = NULL;
	}

	if (batch && batch->tensor) {
		tensor_destroy(batch->tensor);
	}
	ds->pending_batch = NULL;
	ds->pending_item = 0;
	free(batch);
}

/*
 * dataset_add_item: insert a single vector (e.g. image) which fill a
 * single batch item in a tensor, shaped into the dimensions specified
 * for the dataset.
 */
__dso_public int
dataset_add_item(dataset_t *ds, const fpnum_t *values,
    const size_t nbytes, const targets_val_t *targets)
{
	dataset_batch_t *batch;
	vpu_addr_t v;
	fpnum_t *tvec;

	ASSERT(values);
	ASSERT(nbytes > 0);

	if ((batch = dataset_prepare_batch(ds)) == NULL) {
		return -1;
	}
	if ((tensor_get_ivolume(batch->tensor) * sizeof(fpnum_t)) != nbytes) {
		return -1;
	}

	// Copy over the values.
	v = tensor_get_item(batch->tensor, ds->pending_item);
	vpu_mem_copyin(values, &v, nbytes);

	/*
	 * Copy over or set the targets vector.
	 */
	tvec = &batch->targets[ds->pending_item * ds->target_count];

	switch (targets->repr) {
	case DS_TARGETS_IDX:
		ASSERT(targets->idx < ds->target_count);
		tvec[targets->idx] = 1.0;
		break;
	case DS_TARGETS_VEC:
		memcpy(tvec, targets->vec, ds->target_count * sizeof(fpnum_t));
		break;
	}

	// Advance to the next pending item; if the batch is complete, push it.
	if (++ds->pending_item == ds->batch_size) {
		dataset_insert_batch(ds, batch);
		ds->pending_batch = NULL;
		ds->pending_item = 0;
	}
	return 0;
}

tensor_t *
dataset_batch_tensor(const dataset_batch_t *batch)
{
	return batch->tensor;
}

const fpnum_t *
dataset_batch_targets(const dataset_batch_t *batch)
{
	return batch->targets;
}

const fpnum_t *
dataset_item_targets(const dataset_t *ds, const dataset_batch_t *batch,
    const unsigned item)
{
	ASSERT(item < ds->batch_size);
	return &batch->targets[item * ds->target_count];
}
