/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdio.h>
#include <stdbool.h>
#include <stddef.h>
#include <math.h>

#include "tensor.h"
#include "mathsubr.h"

#if FPNUM_BITS == 32
#define	FP_NEAR_EQ_TOLERANCE	(1e-5)
#else
#define	FP_NEAR_EQ_TOLERANCE	(1e-9)
#endif

/*
 * fpnum_nearly_eq: return true if the two floating point numbers are
 * deemed to be "practically" equal.
 */
bool
fpnum_nearly_eq(const fpnum_t a, const fpnum_t b)
{
	const fpnum_t relatively_tolerance = FP_NEAR_EQ_TOLERANCE;
	const fpnum_t absolute_tolerance = FP_NEAR_EQ_TOLERANCE;
	const fpnum_t diff = fabs(b - a);

	if (a == b) {
		return true;
	}
	if (isinf(a) || isinf(b)) {
		return false;
	}
	if (diff <= absolute_tolerance) {
		return true;
	}
	if (diff <= fabs(relatively_tolerance * b)) {
		return true;
	}
	if (diff <= fabs(relatively_tolerance * a)) {
		return true;
	}
	return false;
}

/*
 * fpnum_vec_nearly_eq: floating-point comparison whether the two vectors are
 * nearly equal (i.e. practically equal for all intents or purposes).
 *
 * => Returns true if nearly-equal and false otherwise.
 */
bool
fpnum_vec_nearly_eq(const fpnum_t *x, const fpnum_t *y, size_t n)
{
	for (size_t i = 0; i < n; i++) {
		if (!fpnum_nearly_eq(x[i], y[i])) {
			return false;
		}
	}
	return true;
}

void
fpnum_print(const char *s, const fpnum_t *x, size_t n)
{
	printf("%s{ ", s);
	for (unsigned i = 0; i < n; i++) {
		printf("%6.10lf, ", (double)x[i]);
	}
	printf("}\n");
}
