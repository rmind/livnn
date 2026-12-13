/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * AdamW optimization algorithm.
 *
 * References:
 *
 *	Diederik P. Kingma, Jimmy Lei Ba, (2014), "Adam: A Method for
 *	Stochastic Optimization". https://arxiv.org/pdf/1412.6980
 *
 *	Ilya Loshchilov, Frank Hutter, (2017), "Decoupled Weight Decay
 *	Regularization". https://arxiv.org/pdf/1711.05101
 */

#include <stdlib.h>
#include <string.h>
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
	unsigned long	timestep;
	tensor_t *	buf;
} adamw_t;

static void *	adamw_paramstate_create(optimizer_t *, const weights_param_t *);
static void	adamw_paramstate_destroy(const optimizer_t *, void *);
static size_t	adamw_paramstate_size(const optimizer_t *, void *);
static void	adamw_paramstate_export(const optimizer_t *, void *, void *);
static void	adamw_paramstate_import(const optimizer_t *, void *, const void *);
static void	adamw_update(void *, const vpu_addr_t *, vpu_addr_t *, size_t);

void
adamw_optimizer_init(optimizer_t *ctx)
{
	static const optimizer_ops_t ops = {
		.param_state_create = adamw_paramstate_create,
		.param_state_destroy = adamw_paramstate_destroy,
		.param_state_size = adamw_paramstate_size,
		.param_state_export = adamw_paramstate_export,
		.param_state_import = adamw_paramstate_import,
		.update = adamw_update,
	};
	optim_spec_t *spec = &ctx->spec;

	ctx->ops = &ops;

	if (spec->learning_rate == 0) {
		spec->learning_rate = 0.001;
	}
	if (spec->adamw.weight_decay == 0) {
		spec->adamw.weight_decay = 0.01;
	}
	if (spec->adamw.beta1 == 0) {
		spec->adamw.beta1 = 0.9;
	}
	if (spec->adamw.beta2 == 0) {
		spec->adamw.beta2 = 0.999;
	}
	if (spec->adamw.epsilon == 0) {
		spec->adamw.epsilon = 1e-7;
	}
}

static void *
adamw_paramstate_create(optimizer_t *ctx, const weights_param_t *wp)
{
	const size_t len = wp->size;
	adamw_t *adamw;

	if ((adamw = calloc(1, sizeof(adamw_t))) == NULL) {
		return NULL;
	}
	adamw->ctx = ctx;

	/*
	 * Two items: m, v.  The vectors are initialized to zero.
	 */
	if ((adamw->buf = tensor_create_n(2, 1, 1, len)) == NULL) {
		adamw_paramstate_destroy(ctx, adamw);
		return NULL;
	}

	/*
	 * Also, two temporary buffers for intermediate values; see
	 * adamw_update() for their use.
	 */
	if (optimizer_ensure_tempbuf(ctx, 2, len) == -1) {
		adamw_paramstate_destroy(ctx, adamw);
		return NULL;
	}
	return adamw;
}

static void
adamw_paramstate_destroy(const optimizer_t *, void *state)
{
	adamw_t *adamw = state;

	if (adamw->buf) {
		tensor_destroy(adamw->buf);
	}
	free(adamw);
}

/*
 * Parameter state: the size, serialization and unserialization.
 */

static size_t
adamw_paramstate_size(const optimizer_t *, void *state)
{
	const adamw_t *adamw = state;
	return sizeof(uint64_t) + tensor_get_nbytes(adamw->buf);
}

static void
adamw_paramstate_export(const optimizer_t *, void *state, void *buf)
{
	adamw_t *adamw = state;
	uint64_t timestep;
	uint8_t *bufp = buf;

	/*
	 * Format:
	 *
	 *	| 64-bit timestep | m and v vectors (fpnum_t values) .. |
	 *
	 * WARNING: This may be used for the on-disk storage; keep it
	 * backwards compatible; converted to big-endian.
	 */

	timestep = htobe64(adamw->timestep);
	memcpy(bufp, &timestep, sizeof(timestep));

	bufp += sizeof(timestep);
	tensor_copyout(adamw->buf, (void *)bufp);
}

static void
adamw_paramstate_import(const optimizer_t *, void *state, const void *buf)
{
	adamw_t *adamw = state;
	const uint8_t *bufp = buf;
	uint64_t timestep;

	/*
	 * Mirrors the adamw_paramstate_export() steps.
	 */

	memcpy(&timestep, bufp, sizeof(timestep));
	adamw->timestep = be64toh(timestep);

	bufp += sizeof(timestep);
	tensor_copyin(adamw->buf, (const void *)bufp);
}

/*
 * AdamW: ADAM (Adaptive Moment Estimation) with decoupled weight decay.
 *
 * The algorithm computes individual adaptive learning rates for different
 * parameters.
 */
__hot_func static void
adamw_update(void *state, const vpu_addr_t *dx, vpu_addr_t *x, size_t len)
{
	adamw_t *adamw = state;
	const optimizer_t *ctx = adamw->ctx;
	const optim_spec_t *spec = &ctx->spec;
	const fpnum_t eta = 1;  // just fixed constant for now
	const fpnum_t learning_rate = spec->learning_rate;
	const fpnum_t b1 = spec->adamw.beta1;
	const fpnum_t b2 = spec->adamw.beta2;
	const fpnum_t epsilon = spec->adamw.epsilon;
	fpnum_t weight_decay = spec->adamw.weight_decay;
	vpu_addr_t tmp0 = tensor_get_item(ctx->tmpbuf, 0);
	vpu_addr_t tmp1 = tensor_get_item(ctx->tmpbuf, 1);
	vpu_addr_t m = tensor_get_item(adamw->buf, 0);
	vpu_addr_t v = tensor_get_item(adamw->buf, 1);
	vpu_addr_t dx_sq = tmp0, v_sqrt = tmp0, m_div = tmp1;
	fpnum_t alpha_t, epsilon_hat, b1t, b2t;

	ASSERT(tensor_get_ivolume(adamw->buf) == len);
	ASSERT(tensor_get_ivolume(ctx->tmpbuf) >= len);

	/*
	 * See Kingma & Lei Ba (2014), p. 2, Algorithm 1.
	 *
	 * From the paper, section 2:
	 *
	 *	"The algorithm updates exponential moving averages of the
	 *	gradient (m_t) and the squared gradient (v_t) where the
	 *	hyper-parameters β₁, β₂ ∈ [0, 1) control the exponential
	 *	decay rates of these moving averages.  The moving averages
	 *	themselves are estimates of the 1st moment (the mean) and the
	 *	2nd raw moment (the uncentered variance) of the gradient."
	 *
	 * Notation:
	 *
	 *	α       - step size i.e. the learning rate
	 *	β₁, β₂  - exponential decay rates (b1 and b2 scalars)
	 *	λ       - weight decay, as defined in AdamW (see below)
	 *	η       - scheduled learning rate multiplier (AdamW)
	 *	ε       - epsilon for numeric stability (avoid division by 0)
	 *	x       - weights of the given layer
	 *	dx      - gradient of weights (∂L/∂W)
	 *
	 * The key difference between Adam and AdamW is that the former
	 * proposes applying weight decay (λ) via L2 regularization to the
	 * loss.  AdamW applies it directly during the update of weights.
	 */

	ASSERT(b1 >= 0 && b1 < 1.0);
	ASSERT(b2 >= 0 && b2 < 1.0);

	adamw->timestep++;
	b1t = powf(b1, adamw->timestep);
	b2t = powf(b2, adamw->timestep);

	/*
	 * "Update biased first moment estimate":
	 *
	 *	m = b1 * m + (1 - b1) * dx
	 */
	vec_xmultc(&m, len, b1);  // m *= b1
	vec_xmult_addc(&m, dx, len, 1.0 - b1);  // m += (1 - b1) * dx

	/*
	 * "Update biased second raw moment estimate":
	 *
	 *	v = b2 * v + (1 - b2) * dx²
	 */
	vec_xmultc(&v, len, b2);  // v *= b2
	vec_mult(dx, dx, &dx_sq, len);  // dx²
	vec_xmult_addc(&v, &dx_sq, len, 1.0 - b2);  // v += (1 - b2) * dx²

	/*
	 * Bias-corrected first and second raw moment estimates:
	 *
	 *	m_hat = m / (1 - b1ᵗ)
	 *	v_hat = v / (1 - b2ᵗ)
	 *
	 * However, as noted in the paper at the end of section 2,
	 * the computation can be made more efficient as follows:
	 *
	 *	αᵗ = α * sqrt(1.0 − b2ᵗ) / (1.0 − b1ᵗ)
	 *	x = x − αᵗ * m / (√v + ε̂)
	 *
	 * Where ε̂ = ε * sqrt(1.0 − b2ᵗ), so that the result is exactly
	 * equivalent to the Algorithm 1 (i.e. ε is added to √v_hat
	 * rather than √v).
	 *
	 * In AdamW, the weight decay is applied during the update.
	 * See Loshchilov & Hutter, (2017), p. 3, Algorithm 2:
	 *
	 *	x = x - η(α * m_hat / (√v_hat + ε) + λx)
	 *
	 * We incorporate it into the efficient formula, therefore:
	 *
	 *	x += -η * λx
	 *	x += −η * αᵗ * m / (√v + ε̂)
	 */

	if (spec->adamw.coupled) {
		/*
		 * AdamW-PT: most other frameworks implement the PyTorch
		 * variation where λ is multiplied by α i.e. these two
		 * are coupled.  Let's support this behaviour.
		 */
		weight_decay *= learning_rate;
	} else {
		weight_decay *= eta;
	}

	// x += -λx ; using equivalent: x *= (1 - λ)
	vec_xmultc(x, len, 1.0 - weight_decay);

	vec_copy(&v, &v_sqrt, len);
	vec_xpow(&v_sqrt, len, 0.5);  // √v
	vec_copy(&m, &m_div, len);
	epsilon_hat = epsilon * sqrtf(1.0 - b2t);  // ε̂
	vec_xaddc_div(&m_div, &v_sqrt, len, epsilon_hat);  // m / (√v + ε̂)

	alpha_t = learning_rate * sqrtf(1.0 - b2t) / (1.0 - b1t);  // αᵗ
	vec_xmult_addc(x, &m_div, len, -eta * alpha_t);  // x += -ηαᵗ * m_div
}
