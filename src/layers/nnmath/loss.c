/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Loss functions and their derivatives.
 *
 * References:
 *
 *	Christopher M. Bishop, (1995), "Neural Networks for Pattern
 *	Recognition". Oxford: Clarendon Press.
 */

#include <stdio.h>
#include <math.h>

#include "tensor.h"
#include "mathsubr.h"
#include "layerops.h"
#include "utils.h"

#define	EPSILON		(1e-7)
#define	VAL_CLAMP(x)	(MAX(MIN((x), 1 - EPSILON), EPSILON))

/*
 * Mean squared error (MSE).  Sometimes also referred to as L2 loss.
 *
 * Input: unbounded continuous values; efficient for regression problems,
 * especially when expecting normal error distribution.
 *
 * Formulas:
 *
 *	L = 1/n Σᵢ (tᵢ - pᵢ)²
 *	∂L/∂p = 2/n (pᵢ - tᵢ)
 *
 * Note: p - prediction, y - target.
 */
fpnum_t
mean_squared_error(const fpnum_t * restrict prediction,
   const fpnum_t * restrict target, const unsigned n,
   fpnum_t * restrict grad)
{
	fpnum_t loss = 0;

	ASSERT(n > 0);

	for (unsigned i = 0; i < n; i++) {
		const fpnum_t d = target[i] - prediction[i];
		loss += powf(d, 2);
	}
	if (grad) {
		for (unsigned i = 0; i < n; i++) {
			grad[i] = 2 * (prediction[i] - target[i]) / n;
		}
	}
	return loss / n;
}

/*
 * Binary or Bernoulli cross-entropy loss.
 *
 * Input: probability values between 0 and 1, e.g. from a sigmoid function.
 * Used for binary classification , where the number of classes is restricted
 * to two (C = 2).  Therefore, each sample is strictly either matching (1) or
 * not (0).
 *
 * Formulas (Bishop, 1995, p. 230, eq. 6.120 and 6.121):
 *
 *	L = -(tᵢ * log(pᵢ) + (1 - tᵢ) * log(1 - pᵢ))
 *	∂L/∂p = (pᵢ - tᵢ) / (pᵢ * (1 - pᵢ))
 */
fpnum_t
binary_cross_entropy(const fpnum_t * restrict prediction,
    const fpnum_t * restrict target, const unsigned n,
    fpnum_t * restrict grad)
{
	const fpnum_t reduce = n;  // We take the mean rather than a sum.
	fpnum_t loss = 0;

	ASSERT(n > 0);

	for (unsigned i = 0; i < n; i++) {
		const fpnum_t p_i = VAL_CLAMP(prediction[i]);
		const fpnum_t t1 = target[i] * logf(p_i);
		const fpnum_t t2 = (1 - target[i]) * logf(1 - p_i);
		loss += t1 + t2;
	}
	if (grad) {
		for (unsigned i = 0; i < n; i++) {
			const fpnum_t p_i = VAL_CLAMP(prediction[i]);
			const fpnum_t t1 = p_i - target[i];
			const fpnum_t t2 = p_i * (1 - p_i);
			grad[i] = t1 / t2 / reduce;
		}
	}
	return -loss / reduce;
}
