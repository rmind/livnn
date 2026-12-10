/*
 * This code is in the public domain.
 */

/*
 * Activation functions: CPU implementation.
 */

#include <stddef.h>
#include <math.h>

#include "vpu_cpu_impl.h"
#include "nn.h"
#include "activation.h"
#include "tensor.h"
#include "utils.h"

#define	LEAKY_RELU_ALPHA	(0.01)
#define	SELU_ALPHA		(1.67326)
#define	SELU_LAMBDA		(1.05070)

/*
 * Sigmoid, the standard logistic function: transforms a continuous real
 * number into the range of (0, 1).
 */

static void
sigmoid(const vpu_addr_t *vx, vpu_addr_t *vy, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		y[i] = 1.0 / (1.0 + expf(-x_i));
	}
}

static void
sigmoid_grad(const vpu_addr_t *vx, vpu_addr_t *vz, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict z = vpu_addr_to_ptr(vz);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		const fpnum_t sigmoid_x_i = 1.0 / (1.0 + expf(-x_i));
		z[i] *= sigmoid_x_i * (1 - sigmoid_x_i);
	}
}

/*
 * Hyperbolic tangent function.  The output is between -1 and 1.
 */

static void
tanh_(const vpu_addr_t *vx, vpu_addr_t *vy, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		const fpnum_t e_x = expf(x_i);
		const fpnum_t e_neg_x = expf(-x_i);

		y[i] = (e_x - e_neg_x) / (e_x + e_neg_x);
	}
}

static void
tanh_grad(const vpu_addr_t *vx, vpu_addr_t *vz, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict z = vpu_addr_to_ptr(vz);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		const fpnum_t e_x = expf(x_i);
		const fpnum_t e_neg_x = expf(-x_i);
		const fpnum_t tanh_x_i = (e_x - e_neg_x) / (e_x + e_neg_x);

		z[i] *= 1.0 - powf(tanh_x_i, 2);
	}
}

/*
 * Sigmoid-weighted linear unit (SiLU).
 *
 * Reference (page 4, formula 9 and 10):
 *
 *	Stefan Elfwing, Eiji Uchibe, Kenji Doya, (2017),
 *	"Sigmoid-Weighted Linear Units for Neural Network Function
 *	Approximation in Reinforcement Learning".
 *	https://arxiv.org/pdf/1702.03118
 */

static void
silu(const vpu_addr_t *vx, vpu_addr_t *vy, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		y[i] = x_i * (1.0 / (1.0 + expf(-x_i)));
	}
}

static void
silu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict z = vpu_addr_to_ptr(vz);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		const fpnum_t sigmoid_x_i = 1.0 / (1.0 + expf(-x_i));
		z[i] *= sigmoid_x_i * (1 + (x_i * (1 - sigmoid_x_i)));
	}
}

/*
 * Rectified Linear Unit (ReLU): simply a threshold at zero.
 */

static void
relu(const vpu_addr_t *vx, vpu_addr_t *vy, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < len; i++) {
		y[i] = MAX(x[i], 0.0);
	}
}

static void
relu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict z = vpu_addr_to_ptr(vz);

	for (size_t i = 0; i < len; i++) {
		z[i] *= x[i] > 0;
	}
}

/*
 * Leaky ReLU: gives a small positive slope for negative inputs, instead
 * of cutting them off at zero.
 *
 * This function attempts to fix the dying ReLU problem.  The alpha value
 * should be 0.01 or a similarly small value.
 */

static void
lrelu(const vpu_addr_t *vx, vpu_addr_t *vy, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		y[i] = (x_i > 0) ? x_i : (x_i * LEAKY_RELU_ALPHA);
	}
}

static void
lrelu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict z = vpu_addr_to_ptr(vz);

	for (size_t i = 0; i < len; i++) {
		z[i] *= (x[i] > 0) ? 1 : LEAKY_RELU_ALPHA;
	}
}

/*
 * SELU: Scaled Exponential Linear Unit
 * Note: ELU is just SELU with SELU_LAMBDA = 1.
 *
 * Reference (page 11, formulas 7 and 14):
 *
 *	Günter Klambauer, Thomas Unterthiner, Andreas Mayr, Sepp Hochreiter,
 *	(2017), "Self-Normalizing Neural Networks".
 *	https://arxiv.org/abs/1706.02515v5
 */

static void
selu(const vpu_addr_t *vx, vpu_addr_t *vy, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		const fpnum_t t1 = (x_i > 0) * x_i;
		const fpnum_t t2 = (x_i <= 0) *
		    (SELU_ALPHA * expf(x_i) - SELU_ALPHA);

		y[i] = SELU_LAMBDA * (t1 + t2);
	}
}

static void
selu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, const size_t len)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict z = vpu_addr_to_ptr(vz);

	for (size_t i = 0; i < len; i++) {
		const fpnum_t x_i = x[i];
		const fpnum_t t1 = (x_i > 0) * SELU_LAMBDA;
		const fpnum_t t2 = (x_i <= 0) *
		    (SELU_LAMBDA * SELU_ALPHA * expf(x_i));
		z[i] *= t1 + t2;
	}
}

const activation_func_map_t *
activations_get_func(activation_id_t id)
{
	const activation_func_map_t *func_map = vpu_get_ops(V_ACTIVATIONS);
	ASSERT(func_map);
	return &func_map[id];
}

static void __constructor_p(1000)
activations_cpu_ops_register(void)
{
	static const activation_func_map_t func_map[] = {
		[FUNC_SIGMOID]		= { sigmoid,	sigmoid_grad	},
		[FUNC_TANH]		= { tanh_,	tanh_grad	},
		[FUNC_SILU]		= { silu,	silu_grad	},
		[FUNC_RELU]		= { relu,	relu_grad	},
		[FUNC_LEAKY_RELU]	= { lrelu,	lrelu_grad	},
		[FUNC_SELU]		= { selu,	selu_grad	},
	};
	vpu_register_ops(VPU_CPU, V_ACTIVATIONS, func_map, NULL);
}
