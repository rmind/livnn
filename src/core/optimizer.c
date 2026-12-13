/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Optimizer interface.
 *
 * - Abstracts algorithms for the stochastic optimization.
 * - Performs the actual update of the weights (learnable parameters).
 * - Applies L2 regularization (sometimes referred to as weight decay).
 *
 * Note: although L2 regularization is, mathematically, a term added to
 * the loss function, the optimization interface is a more practical
 * place to apply its gradient.
 */

#include <stdlib.h>
#include <string.h>

#define	_OPTIM_PRIVATE
#include "nn_impl.h"
#include "weights.h"
#include "tensor.h"
#include "optimizer.h"
#include "vector.h"
#include "utils.h"

optimizer_t *
optimizer_create(const optim_spec_t *initspec)
{
	optimizer_t *ctx;
	optim_spec_t *spec;

	if ((ctx = calloc(1, sizeof(optimizer_t))) == NULL) {
		return NULL;
	}

	/* Copy over the initial (hyper)parameters. */
	spec = &ctx->spec;
	memcpy(spec, initspec, sizeof(optim_spec_t));

	ctx->algo = spec->algo;
	switch (spec->algo) {
	case OPTIM_ADAMW:
		adamw_optimizer_init(ctx);
		break;
	case OPTIM_SGD:
		sgd_optimizer_init(ctx);
		break;
	default:
		free(ctx);
		return NULL;
	}
	ASSERT(spec->learning_rate);
	ASSERT(ctx->ops);
	return ctx;
}

void
optimizer_destroy(optimizer_t *ctx)
{
	if (ctx->tmpbuf) {
		tensor_destroy(ctx->tmpbuf);
	}
	free(ctx);
}

int
optimizer_ensure_tempbuf(optimizer_t *ctx, unsigned nbufs, size_t len)
{
	tensor_t *tmpbuf;

	if (nbufs == 0) {
		return 0;
	}

	/*
	 * Allocate global temporary buffers, if the algorithm requires.
	 *
	 * Allocate the buffer based on greatest seen parameter size and
	 * the greatest requested number of buffers.  Simply re-allocate
	 * as needed, as we initialize layers.
	 */
	if ((tmpbuf = ctx->tmpbuf) != NULL) {
		const unsigned cur_nbufs = tmpbuf->batch_size;
		const size_t cur_len = tensor_get_ivolume(tmpbuf);

		if (cur_nbufs >= nbufs && cur_len >= len) {
			return 0;
		}
		nbufs = MAX(nbufs, cur_nbufs);
		len = MAX(len, cur_len);
		tensor_destroy(tmpbuf);
	}
	ctx->tmpbuf = tensor_create_n(nbufs, 1, 1, len);
	return ctx->tmpbuf ? 0 : -1;
}

/*
 * Initialize/destroy the state for all learnable parameters.
 */

int
optimizer_wstate_init(optimizer_t *ctx, weights_t *w)
{
	void *state;

	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		const weights_param_t wp = weights_get(w, i);

		// If unused or non-learnable parameter, just skip.
		if (wp.size == 0 || (wp.flags & WP_NO_UPDATE) != 0) {
			continue;
		}
		if ((state = ctx->ops->param_state_create(ctx, &wp)) == NULL) {
			optimizer_wstate_destroy(ctx, w);
			return -1;
		}
		weights_param_setstate(w, i, state);
	}
	return 0;
}

void
optimizer_wstate_destroy(const optimizer_t *ctx, weights_t *w)
{
	void *state;

	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		if ((state = weights_param_getstate(w, i)) != NULL) {
			ctx->ops->param_state_destroy(ctx, state);
			weights_param_setstate(w, i, NULL);
		}
	}
}

/*
 * optimizer_wstate_nbytes: get the size (in bytes) of the optimizer state.
 * It's a combined size of all parameters.
 */
size_t
optimizer_wstate_nbytes(const optimizer_t *ctx, weights_t *w)
{
	size_t nbytes = 0;
	void *state;

	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		if (ctx->ops->param_state_size == NULL)
			continue;
		if ((state = weights_param_getstate(w, i)) == NULL)
			continue;
		nbytes += ctx->ops->param_state_size(ctx, state);
	}
	return nbytes;
}

/*
 * optimizer_wstate_export: export (serialize) the optimizer state for all
 * parameters into an allocated memory buffer.
 *
 * => Each algorithm provides its own export operation.  The representation
 *    must be suitable for the on-disk storage.
 *
 * => It is the caller's responsibility to obtain the buffer size using
 *    the optimizer_wstate_nbytes() function.
 */
void *
optimizer_wstate_export(const optimizer_t *ctx, weights_t *w)
{
	const size_t nbytes = optimizer_wstate_nbytes(ctx, w);
	void *buf, *state;
	size_t state_size;
	uint8_t *bufp;

	if ((buf = calloc(1, nbytes)) == NULL) {
		return NULL;
	}
	bufp = buf;
	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		if (ctx->ops->param_state_size == NULL)
			continue;
		if ((state = weights_param_getstate(w, i)) == NULL)
			continue;
		if ((state_size = ctx->ops->param_state_size(ctx, state)) == 0)
			continue;

		ctx->ops->param_state_export(ctx, state, bufp);
		bufp += state_size;
	}
	return buf;
}

/*
 * optimizer_wstate_import: set the optimizer state for each parameter
 * by importing (unserializing) it from the given buffer.
 *
 * => Mirrors the optimizer_wstate_export().
 * => The buffer size must be equal to the optimizer_wstate_nbytes() result.
 */
void
optimizer_wstate_import(const optimizer_t *ctx, weights_t *w, const void *buf)
{
	const uint8_t *bufp = buf;
	size_t state_size;
	void *state;

	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		if (ctx->ops->param_state_size == NULL)
			continue;
		if ((state = weights_param_getstate(w, i)) == NULL)
			continue;
		if ((state_size = ctx->ops->param_state_size(ctx, state)) == 0)
			continue;

		ctx->ops->param_state_import(ctx, state, bufp);
		bufp += state_size;
	}
}

static inline void
optimizer_regularize(const optimizer_t *ctx, weights_param_t *dwp,
    weights_param_t *wp)
{
	const optim_spec_t *spec = &ctx->spec;

	/*
	 * If L2 regularization strength (λ) is set to zero, then L2
	 * regularization is disabled.
	 */
	if (!spec->l2_reg_strength) {
		return;
	}

	/*
	 * Apply L2 regularization before the update.
	 *
	 *	R(W) = 1/2 ∑ₖ∑ₗWₖₗ²
	 *	L = loss-func + λR(W)
	 *
	 * Derivative of the term:
	 *
	 *	∂/∂W (1/2 λW²) = λW
	 */
	vec_xmult_addc(&dwp->values, &wp->values,
	    wp->size, spec->l2_reg_strength);
}

/*
 * optimizer_update: update each parameter given its derivative.
 * This is where stochastic optimization is performed.
 */
void
optimizer_update(const optimizer_t *ctx, const weights_t *dw, weights_t *w)
{
	void *state;

	ASSERT(ctx && ctx->ops && dw && w);
	ASSERT(weights_is_eq_spec(w, dw));

	for (unsigned i = 0; i < W_PARAM_COUNT; i++) {
		weights_param_t dwp = weights_get(dw, i);
		weights_param_t wp = weights_get(w, i);

		if ((state = weights_param_getstate(w, i)) == NULL) {
			/* No parameter or it is non-learnable. */
			continue;
		}
		ASSERT((wp.flags & WP_NO_UPDATE) == 0);
		optimizer_regularize(ctx, &dwp, &wp);
		ctx->ops->update(state, &dwp.values, &wp.values, wp.size);
	}
	vpu_flush();
}
