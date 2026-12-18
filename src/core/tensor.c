/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Tensor abstracts the dimensions and the volume passed to the layers.
 * We will use tensor as an input and output of the layers.
 *
 * This abstraction enables easier memory management (including the support
 * for the GPU-powered computations).
 *
 * Tensor is a 4-dimensional structure defined by:
 *
 *	[B = batch_size, C = channels, H = height, W = width]
 *
 * Channels and batch items are stacked up together, therefore the values
 * are physically expressed as the following multi-dimensional C array:
 *
 *	const fpnum_t values[3][3][2][4] = {
 *		{
 *			// batch item 1
 *			{
 *				// channel 1
 *				{ 1, 2, 3, 4 },
 *				{ 5, 6, 7, 8 },
 *			},
 *			{
 *				// channel 2
 *				...
 *			},
 *			{
 *				// channel 3
 *				...
 *			},
 *		},
 *		{
 *			// batch item 2
 *			...
 *		},
 *		{
 *			// batch item 3
 *			...
 *		},
 *	};
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define _TENSOR_PRIVATE
#include "tensor_impl.h"
#include "vector.h"
#include "utils.h"

/*
 * tensor_create: create tensor and allocate a memory buffer for values.
 */
__dso_public tensor_t *
tensor_create_n(unsigned b, unsigned c, unsigned h, unsigned w)
{
	tensor_t *t;
	size_t nbytes;

	ASSERT(b > 0 && c > 0 && h > 0 && w > 0);

	nbytes = (b * c * h * w) * sizeof(fpnum_t);  // total volume
	ASSERT(nbytes > 0);

	if ((t = calloc(1, sizeof(tensor_t))) == NULL) {
		return NULL;
	}
	t->refcnt = 1;
	t->batch_capacity = b;
	t->batch_size = b;
	t->dims.nchan = c;  // number of channels or depth
	t->dims.height = h;
	t->dims.width = w;

	if ((t->memobj = vpu_mem_alloc(nbytes, VPU_RDWR)) == NULL) {
		tensor_destroy(t);
		return NULL;
	}
	t->base_addr = vpu_mem_addr(t->memobj);
	return t;
}

__dso_public tensor_t *
tensor_create(unsigned b, const tensor_dims_t *dims)
{
	return tensor_create_n(b, dims->nchan, dims->height, dims->width);
}

__dso_public void
tensor_destroy(tensor_t *t)
{
	ASSERT(t->refcnt > 0);
	if (--t->refcnt) {
		return;
	}
	if (t->_values) {
		tensor_map_release(t);
	}
	if (t->memobj) {
		vpu_mem_free(t->memobj);
	}
	memset(t, 0, sizeof(tensor_t));  // diagnostic
	free(t);
}

/*
 * Referencing and release indicator.
 */

void
tensor_incref(tensor_t *t)
{
	ASSERT(t->refcnt > 0);
	t->refcnt++;
}

void
tensor_decref(tensor_t *t)
{
	ASSERT(t->refcnt > 0);
	tensor_destroy(t);
}

/*
 * tensor_copyin: copy from the specified memory buffer to the tensor,
 * likely making a CPU to GPU memory copy.
 */
__dso_public void
tensor_copyin(tensor_t *t, const fpnum_t *v)
{
	vpu_mem_copyin(v, &t->base_addr, tensor_get_nbytes(t));
}

/*
 * tensor_copyout: copy from tensor (potentially GPU memory) to the
 * specified memory buffer (CPU memory).
 */
__dso_public void
tensor_copyout(tensor_t *t, fpnum_t *v)
{
	vpu_mem_copyout(&t->base_addr, v, tensor_get_nbytes(t));
}

/*
 * tensor_copy_from: copy the values from one tensor to another.
 */
__dso_public void
tensor_copy_from(tensor_t *t, const tensor_t *t_from)
{
	const size_t n = tensor_get_size(t);
	const vpu_addr_t *vt_in = &t_from->base_addr;
	vpu_addr_t *vt_out = &t->base_addr;

	ASSERT(n <= tensor_get_size(t_from));
	vec_copy(vt_in, vt_out, n);
}

/*
 * tensor_set_batchsize: change batch size, as long as it's within capacity.
 * This accommodates partial batches, where size may change temporarily.
 */
int
tensor_set_batchsize(tensor_t *t, unsigned b)
{
	if (b == 0 || b > t->batch_capacity) {
		return -1;
	}
	t->batch_size = b;
	return 0;
}

const tensor_dims_t *
tensor_dims(const tensor_t *t)
{
	return &t->dims;
}

__dso_public unsigned
tensor_get_dims(const tensor_t *t, tensor_dims_t *dims)
{
	memcpy(dims, &t->dims, sizeof(tensor_dims_t));
	return t->batch_size;
}

/*
 * tensor_get_dim: get a single dimension referenced by a its index.
 *
 * - The index starts with 1 and the first dimension is C (channels).
 * - We skip zero as it may mean the batch size.
 */
ssize_t
tensor_get_dim(const tensor_dims_t *dims, unsigned idx)
{
	const unsigned dv[] = { 0, dims->nchan, dims->height, dims->width };
	return (idx && idx < __arraycount(dv)) ? dv[idx] : -1;
}

/*
 * tensor_set_dim: set a single dimension references by a its index.
 *
 * => Mirrors tensor_get_dim().
 */
int
tensor_set_dim(tensor_dims_t *dims, unsigned idx, unsigned val)
{
	unsigned *dv[] = { NULL, &dims->nchan, &dims->height, &dims->width };

	if (idx && idx < __arraycount(dv)) {
		*dv[idx] = val;
		return 0;
	}
	return -1;
}

/*
 * tensor_get_nbytes: get the total number of bytes in the tensor.
 */
__dso_public size_t
tensor_get_nbytes(const tensor_t *t)
{
	return tensor_get_size(t) * sizeof(fpnum_t);
}

/*
 * tensor_get_size: get the total number of values in the tensor.
 */
__dso_public size_t
tensor_get_size(const tensor_t *t)
{
	return (size_t)t->batch_size * tensor_get_ivolume(t);
}

/*
 * tensor_get_ivolume: get the total volume of a batch item.
 */
__dso_public size_t
tensor_get_ivolume(const tensor_t *t)
{
	const tensor_dims_t *dims = &t->dims;
	return (size_t)dims->nchan * dims->height * dims->width;
}

/*
 * tensor_get_cvolume: get the volume of a single channel.
 */
__dso_public size_t
tensor_get_cvolume(const tensor_t *t)
{
	const tensor_dims_t *dims = &t->dims;
	return (size_t)dims->height * dims->width;
}

/*
 * tensor_get_vals: get the memory reference to the tensor values.
 */
vpu_addr_t
tensor_get_vals(tensor_t *t)
{
	return t->base_addr;
}

/*
 * tensor_get_item: get the given item values (pointer to the start).
 */
vpu_addr_t
tensor_get_item(tensor_t *t, unsigned i)
{
	const size_t batch_size = tensor_get_ivolume(t);
	const size_t off = batch_size * i;

	ASSERT(i < t->batch_size);

	return vpu_mem_addr_at(&t->base_addr, off);
}

/*
 * tensor_get_chan: get the given channel values i.e. pointer to
 * the start of the values.
 */
vpu_addr_t
tensor_get_chan(tensor_t *t, unsigned i, unsigned channel)
{
	const tensor_dims_t *dims = &t->dims;
	const size_t chan_size = dims->height * dims->width;
	const size_t item_size = chan_size * dims->nchan;
	const size_t off = (item_size * i) + (chan_size * channel);

	ASSERT(i < t->batch_size && channel < dims->nchan);

	return vpu_mem_addr_at(&t->base_addr, off);
}

/*
 * tensor_map_vals: memory-map the tensor object (potentially, GPU memory).
 *
 * => Provides a global read-write mapping.  Global means that multiple
 *    tensor_map_vals() result in the same mapping.
 *
 * => The mapping may be released with tensor_map_release(); it is also
 *    released during the tensor destruction.
 */
__dso_public fpnum_t *
tensor_map_vals(tensor_t *t)
{
	if (!t->_values) {
		t->_values = vpu_mem_map(&t->base_addr, VPU_RDWR);
	}
	return t->_values;
}

fpnum_t *
tensor_map_item(tensor_t *t, unsigned i)
{
	const size_t batch_size = tensor_get_ivolume(t);
	fpnum_t *v = tensor_map_vals(t);
	return v + (batch_size * i);
}

fpnum_t *
tensor_map_chan(tensor_t *t, unsigned i, unsigned channel)
{
	const tensor_dims_t *dims = &t->dims;
	const size_t chan_size = dims->height * dims->width;
	const size_t item_size = chan_size * dims->nchan;
	fpnum_t *v = tensor_map_vals(t);

	ASSERT(i < t->batch_size && channel < dims->nchan);
	return v + (item_size * i) + (chan_size * channel);
}

__dso_public void
tensor_map_release(tensor_t *t)
{
	if (t->_values) {
		vpu_mem_unmap(&t->base_addr, t->_values);
		t->_values = NULL;
	}
}

/*
 * Misc functions.
 */

__dso_public bool
tensor_eq_dims(const tensor_dims_t *d1, const tensor_dims_t *d2)
{
	return (
	    d1->nchan == d2->nchan &&
	    d1->height == d2->height &&
	    d1->width == d2->width
	);
}

bool
tensor_is_zero(const tensor_dims_t *dims)
{
	static const tensor_dims_t zero_dims = { 0 };
	return tensor_eq_dims(dims, &zero_dims);
}

__dso_public void
tensor_print(const char *s, tensor_t *t)
{
	const tensor_dims_t *dims = &t->dims;
	fpnum_t *v_base = vpu_mem_map(&t->base_addr, VPU_RDONLY);
	const unsigned indent = 4;

	printf("// %s tensor [B = %u, C = %u, H = %u, W = %u]\n",
	    s, t->batch_size, dims->nchan, dims->height, dims->width);

	for (unsigned i = 0; i < t->batch_size; i++) {
		const fpnum_t *v = v_base + (tensor_get_ivolume(t) * i);
		matrix_t *m;

		printf("// batch item %u\n{\n", i);
		for (unsigned c = 0; c < dims->nchan; c++) {
			printf("%*s// channel %u\n", indent, "", c);
			m = matrix_from_array(dims->height, dims->width, v);
			matrix_print("", m);
			matrix_destroy(m);

			v += tensor_get_cvolume(t);
		}
		puts("},");
	}
	vpu_mem_unmap(&t->base_addr, v_base);
}
