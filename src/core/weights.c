/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * The weights structure abstracts the parameters, which are primarily
 * learnable parameters.
 *
 * NOTE: We collectively refer to them as "weights", even though biases
 * are not the same as weights and some layers may have other kinds of
 * learnable or non-learnable parameters.
 *
 * The "weights" abstraction has similarities with the tensor structure
 * and serves a similar purpose.  This interface abstracts:
 *
 * - Two parameters, typically weights and biases, but there may be others.
 *
 * - Provides accumulator buffers for intermediate derivatives.
 *
 * - Difference between learnable and non-learnable parameters.
 *
 * - Accommodation of the local (per-parameter) optimizer state.
 *
 * TODO: Accommodate the bias computation as part of matrix multiplication?
 */

#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#define	_TENSOR_PRIVATE
#include "tensor_impl.h"
#include "weights.h"
#include "vector.h"
#include "utils.h"

struct weights {
	weights_param_t	params[W_PARAM_COUNT];
	void *		optimizer_ctx[W_PARAM_COUNT];

	uint32_t	wflags;
	size_t		total_volume;

	vpu_mem_t *	memobj;
	fpnum_t *	_values;  // ONLY for weights_map_values()
	size_t		accbuf_off;
};

#define	WEIGHTS_ALIGN(x)	roundup2((x), 64)

weights_t *
weights_create(unsigned flags, const weights_spec_t *ws)
{
	weights_t *w;
	size_t nbytes, off;

	if ((w = calloc(1, sizeof(weights_t))) == NULL) {
		return NULL;
	}
	w->wflags = flags;

	/*
	 * Count the number of parameters and the total volume.
	 */
	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		const size_t sz = ws->sizes[i];
		if (sz) {
			w->params[i].size = sz;
			w->params[i].flags = ws->flags[i];
			w->total_volume += sz;
		}
	}
	nbytes = w->total_volume * sizeof(fpnum_t);

	/*
	 * Do we need the accumulator buffers?  Double the memory allocation
	 * and compute the offset to the start of the buffers.
	 */
	if (w->wflags & W_ACCUM_BUF) {
		w->accbuf_off = WEIGHTS_ALIGN(nbytes);
		nbytes = WEIGHTS_ALIGN(nbytes) * 2;
	}

	/*
	 * Allocate the memory for parameters and any buffers.
	 * Set the base pointers for each parameter.
	 *
	 * XXX: contiguous vs alignment for each param
	 * (note: weights_copyout() relies on the contiguous layout)
	 */
	if ((w->memobj = vpu_mem_alloc(nbytes, VPU_RDWR)) == NULL) {
		weights_destroy(w);
		return NULL;
	}
	off = 0;
	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		weights_param_t *param = &w->params[i];

		if (param->size) {
			param->values = (vpu_addr_t){
				.obj = w->memobj,
				.off = off * sizeof(fpnum_t),
			};
			off += param->size;
		}
	}
	return w;
}

void
weights_destroy(weights_t *w)
{
	if (w->_values) {
		vpu_addr_t vw = vpu_mem_addr(w->memobj);
		vpu_mem_unmap(&vw, w->_values);
	}
	if (w->memobj) {
		vpu_mem_free(w->memobj);
	}
	free(w);
}

/*
 * weights_total_size: total size of all parameters (including W_PARAM_AUX)
 * in units (rather than bytes).
 *
 * Note: this does not include the accumulator buffer.
 */
size_t
weights_total_size(const weights_t *w)
{
	return w->total_volume;
}

void
weights_zero(weights_t *wp)
{
	// Zero, including any accumulator buffers (W_ACCUM_BUF).
	vpu_addr_t vm = vpu_mem_addr(wp->memobj);
	vec_init(&vm, 0, wp->total_volume);
}

weights_param_t
weights_get(const weights_t *w, weights_id_t i)
{
	ASSERT(i < W_PARAM_COUNT);
	return (weights_param_t)w->params[i];
}

vpu_addr_t
weights_get_values(weights_t *w, weights_id_t i)
{
	ASSERT(i < W_PARAM_COUNT);
	return w->params[i].values;
}

/*
 * weights_copyout: copy out the first n values of the weights, where
 * n is in units (rather than bytes) and at most weights_total_size().
 * The output vector must have space for at least n values.
 *
 * => The parameters in the output vector will be laid out contiguously
 *    and in order (W_PARAM_0, W_PARAM_1, etc).
 *
 * => Returns 0 on success and -1 on failure.
 */
int
weights_copyout(weights_t *w, fpnum_t *v, size_t n)
{
	vpu_addr_t vw = vpu_mem_addr(w->memobj);

	ASSERT(n <= weights_total_size(w));
	return vpu_mem_copyout(&vw, v, n * sizeof(fpnum_t)) == 0 ? 0 : -1;
}

fpnum_t *
weights_map_values(weights_t *w, weights_id_t i)
{
	vpu_addr_t vp = weights_get_values(w, i);

	if (!w->_values) {
		vpu_addr_t vw = vpu_mem_addr(w->memobj);
		if ((w->_values = vpu_mem_map(&vw, VPU_RDWR)) == NULL) {
			return NULL;
		}
	}
	return (fpnum_t *)((uintptr_t)w->_values + vp.off);
}

/*
 * weights_get_accbuf: get the accumulator buffer (if it was allocated).
 * It is typically used as a temporary buffer for intermediate computations.
 */
vpu_addr_t
weights_get_accbuf(weights_t *w, weights_id_t i)
{
	vpu_addr_t vm = { 0 };

	ASSERT(i < W_PARAM_COUNT);

	if ((w->wflags & W_ACCUM_BUF) == 0) {
		return vm;
	}
	vm = weights_get_values(w, i);
	vm.off += w->accbuf_off;
	return vm;
}

/*
 * Optimizer state helpers.
 */
void *
weights_param_getstate(weights_t *w, weights_id_t i)
{
	ASSERT(i < W_PARAM_COUNT);
	return w->optimizer_ctx[i];
}

void
weights_param_setstate(weights_t *w, weights_id_t i, void *ctx)
{
	ASSERT(i < W_PARAM_COUNT);
	w->optimizer_ctx[i] = ctx;
}

/*
 * Weights as tensor.
 */

tensor_t *
weights_to_tensor(weights_t *w, const weights_id_t i)
{
	weights_param_t param;
	tensor_t *t;

	if ((unsigned)i >= W_PARAM_COUNT) {
		return NULL;
	}
	param = weights_get(w, i);
	if (param.size == 0) {
		return NULL;
	}

	if ((t = calloc(1, sizeof(tensor_t))) == NULL) {
		return NULL;
	}
	t->batch_capacity = 1;
	t->batch_size = 1;
	t->dims.nchan = 1;
	t->dims.height = 1;
	t->dims.width = param.size;
	t->base_addr = param.values;
	return t;
}

/*
 * weights_is_eq_spec: check that the weights have equal specification
 * i.e. the same number of parameters and their sizes.
 */
bool
weights_is_eq_spec(const weights_t *w1, const weights_t *w2)
{
	if (w1 == NULL && w2 == NULL) {
		return true;
	}
	if (weights_total_size(w1) != weights_total_size(w2)) {
		return false;
	}
	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		if (w1->params[i].size != w2->params[i].size) {
			return false;
		}
	}
	return true;
}

void
weights_print(const char *s, const weights_t *wp)
{
	static const char *name[W_PARAM_COUNT] = { "W: ", "B: ", "A: " };

	printf("// %s weights\n", s);
	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		const weights_param_t p = weights_get(wp, i);
		if (p.size) {
			vec_print(name[i], &p.values, p.size);
		}
	}
}
