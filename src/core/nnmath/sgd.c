/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Stochastic gradient descent (SGD).
 *
 * References:
 *
 *	Ilya Sutskever, James Martens, George Dahl, Geoffrey Hinton, (2013),
 *	"On the importance of initialization and momentum in deep learning".
 *	https://dl.acm.org/doi/10.5555/3042817.3043064
 */

#include <stdlib.h>
#include <math.h>

#define	_OPTIM_PRIVATE
#include "nn.h"
#include "weights.h"
#include "tensor_impl.h"
#include "optimizer.h"
#include "vector.h"
#include "utils.h"

typedef struct {
	const optimizer_t *ctx;
	tensor_t *vx;
} sgd_t;

static void *	sgd_paramstate_create(optimizer_t *, const weights_param_t *);
static void	sgd_paramstate_destroy(const optimizer_t *, void *);
static size_t	sgd_paramstate_size(const optimizer_t *, void *);
static void	sgd_paramstate_export(const optimizer_t *, void *, void *);
static void	sgd_paramstate_import(const optimizer_t *, void *, const void *);

static void	sgd_update(void *, const vpu_addr_t *, vpu_addr_t *, size_t);

void
sgd_optimizer_init(optimizer_t *ctx)
{
	static const optimizer_ops_t ops = {
		.param_state_create = sgd_paramstate_create,
		.param_state_destroy = sgd_paramstate_destroy,
		.param_state_size = sgd_paramstate_size,
		.param_state_export = sgd_paramstate_export,
		.param_state_import = sgd_paramstate_import,
		.update = sgd_update,
	};
	optim_spec_t *spec = &ctx->spec;

	ctx->ops = &ops;

	if (spec->learning_rate == 0) {
		spec->learning_rate = 0.01;
	}
}

static void *
sgd_paramstate_create(optimizer_t *ctx, const weights_param_t *wp)
{
	sgd_t *sgd;

	if ((sgd = calloc(1, sizeof(sgd_t))) == NULL) {
		return NULL;
	}
	sgd->ctx = ctx;

	if (ctx->spec.sgd.momentum) {
		if ((sgd->vx = tensor_create_n(1, 1, 1, wp->size)) == NULL) {
			free(sgd);
			return NULL;
		}
	}
	return sgd;
}

static void
sgd_paramstate_destroy(const optimizer_t *, void *state)
{
	sgd_t *sgd = state;

	if (sgd->vx) {
		tensor_destroy(sgd->vx);
	}
	free(sgd);
}

/*
 * Parameter state: size (in bytes), serialization and unserialization.
 */

static size_t
sgd_paramstate_size(const optimizer_t *, void *state)
{
	const sgd_t *sgd = state;
	return sgd->vx ? tensor_get_nbytes(sgd->vx) : 0;
}

static void
sgd_paramstate_export(const optimizer_t *, void *state, void *buf)
{
	const sgd_t *sgd = state;

	/*
	 * WARNING: This is used for the on-disk store.
	 */
	ASSERT(sgd->vx != NULL);
	tensor_copyout(sgd->vx, buf);
}

static void
sgd_paramstate_import(const optimizer_t *, void *state, const void *buf)
{
	sgd_t *sgd = state;

	// Mirrors sgd_paramstate_export().
	ASSERT(sgd->vx != NULL);
	tensor_copyin(sgd->vx, buf);
}

/*
 * Stochastic gradient descent.  In practice, it is actually used as
 * a mini-batch gradient descent.
 */
__hot_func static void
sgd_update(void *state, const vpu_addr_t *dx, vpu_addr_t *x, size_t len)
{
	sgd_t *sgd = state;
	const optimizer_t *ctx = sgd->ctx;
	const optim_spec_t *spec = &ctx->spec;

	if (spec->sgd.momentum) {
		vpu_addr_t vx = tensor_get_item(sgd->vx, 0);

		/*
		 * SGD + Momentum:
		 *
		 *	vx = μ * vx - learning_rate * dx
		 *	x += vx
		 */
		vec_xmultc(&vx, len, spec->sgd.momentum);
		vec_xmult_addc(&vx, dx, len, -spec->learning_rate);
		vec_xadd(x, &vx, len);
	} else {
		/*
		 * SGD:
		 *
		 *	x += - learning_rate * dx
		 */
		vec_xmult_addc(x, dx, len, -spec->learning_rate);
	}
}
