/*
 * Unit tests: dataset interface.
 * This code is in the public domain.
 */

#include <stdio.h>

#include "nn_impl.h"
#include "tensor.h"
#include "weights.h"
#include "dataset.h"
#include "utils.h"

#include "helpers.h"

/*
 * 5 images of 3x1x1 dimension.
 */

static const tensor_dims_t TEST_DIMS = {
	.nchan = 3, .height = 1, .width = 1
};

static const fpnum_t TEST_V[5][3] = {
	{ 10., 0.0, 10. },
	{ 0.1, 0.2, 0.3 },
	{ 0.4, 0.5, 0.6 },
	{ 0.7, 0.8, 0.9 },
	{ 0.0, 10., 0.0 },
};

/*
 * Target indexes for each image.
 */

static const unsigned TEST_T[__arraycount(TEST_V)] = {
	1, 0, 2, 1, 2
};

static void
dataset_test(unsigned batch_size, unsigned expected_images, unsigned flags)
{
	dataset_t *ds;
	dataset_batch_t *batch;
	dataset_iter_t iter;
	unsigned i, total_len;
	int ret;

	ds = dataset_create(batch_size, &TEST_DIMS, 3);
	TASSERT(ds);

	/*
	 * Add all images.
	 */
	dataset_begin(ds);
	for (i = 0; i < __arraycount(TEST_V); i++) {
		const targets_val_t tv = {
			.repr = DS_TARGETS_IDX,
			.idx = TEST_T[i],
		};
		const size_t len = sizeof(TEST_V[i]);
		const fpnum_t *v = TEST_V[i];

		ret = dataset_add_item(ds, v, len, &tv);
		TASSERT(ret == 0);
	}
	dataset_finish(ds, flags);

	/*
	 * Iterate the tensors and batches, verifying that the returned
	 * tensors contain the expected image vectors.
	 */
	i = 0;
	total_len = 0;
	dataset_iter_reset(ds, &iter);
	while ((batch = dataset_iter_batch(&iter)) != NULL) {
		tensor_t *t = dataset_batch_tensor(batch);
		const size_t len = t->batch_size * sizeof(TEST_V[i]);
		const fpnum_t *v = TEST_V[i];

		TASSERT(i + t->batch_size <= __arraycount(TEST_V));
		TASSERT(validate_tensor(t, t->batch_size, 3, 1, 1, v, len));
		total_len += len;

		for (unsigned it = 0; it < t->batch_size; it++) {
			const fpnum_t *tvec =
			    dataset_item_targets(ds, batch, it);
			const unsigned target_idx = TEST_T[i];
			TASSERT(tvec[target_idx] == 1.0);
			i++;
		}
	}
	TASSERT(i == expected_images);
	TASSERT((flags & DS_DISCARD_LAST) != 0 || total_len == sizeof(TEST_V));

	dataset_destroy(ds);
}

int
main(void)
{
	dataset_test(1, 5, 0);
	dataset_test(2, 5, 0);
	dataset_test(2, 4, DS_DISCARD_LAST);
	puts("OK");
	return 0;
}
