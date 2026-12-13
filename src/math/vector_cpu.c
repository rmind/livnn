/*
 * This code is in the public domain.
 */

/*
 * Vector and other mathematical operations.
 *
 * - The subroutines facilitate vectorization.
 * - Many can be translated to BLAS, but we use different naming convention.
 *
 * Convention for consistency:
 *
 * - Argument order: if not performing an in-place update, e.g. like in
 *   vec_xadd(), then place input(s) first and output last.  For example,
 *   vec_copy() is like BSD bcopy(3) rather than C90 memcpy(3).
 *
 * - Function naming: if function is performing an in-place update, then
 *   prefix the first operation in the name with 'x', e.g. vec_xadd(); if
 *   operation is using a scalar, then suffix its name it with 'c' (for
 *   constant), e.g. vec_xmult_addc().
 *
 * - Variable naming:
 *
 *     Vector naming: x, y, z
 *     Scalar naming: a, b, c and so on.
 *     Number of elements/quantity: n (also m)
 *     Iterators: i, j, k
 *
 * - In this module: VPU memory references are prefixed with "v", e.g. "vx",
 *   while the pointer to the float numbers (fpnum_t) is just "x".
 */

#include <stdio.h>
#include <math.h>
#include <string.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"

#if defined(__has_include) && __has_include(<cblas.h>)
#include <cblas.h>
#endif

#if defined(__has_include) && __has_include(<cblas64.h>)
#include <cblas64.h>
#endif

#pragma GCC diagnostic pop

#define	_VEC_IMPL_PRIVATE
#include "vpu_cpu_impl.h"
#include "vector.h"
#include "matrix.h"
#include "utils.h"

/*
 * vec_cpu_init: initialize vector or its range to the given value.
 */

static void
vec_cpu_init(vpu_addr_t *vx, const fpnum_t c, size_t off, size_t n)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);

	for (size_t i = 0; i < n; i++) {
		x[i + off] = c;
	}
}

static void
vec_cpu_copy(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	const fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < n; i++) {
		y[i] = x[i];
	}
}

/*
 * vec_cpu_matmul: compute the matrix product of two matrices.
 */
static int
vec_cpu_matmul(const matrix_t *a, const matrix_t *b,
    matrix_t *c, unsigned flags)
{
	unsigned a_rows = a->rows, a_columns = a->columns;
	unsigned b_rows = b->rows, b_columns = b->columns;

	if (flags & MATRIX_A_T) {
		SWAP(a_rows, a_columns);
	}
	if (flags & MATRIX_B_T) {
		SWAP(b_rows, b_columns);
	}

	/*
	 * MxK (A) . KxN (B) => MxN (C)
	 */
	if (a_columns != b_rows) {
		return -1;
	}
	if (c->rows != a_rows || c->columns != b_columns) {
		return -1;
	}
	cblas_sgemm(
	    CblasRowMajor,
	    (flags & MATRIX_A_T) ? CblasTrans : CblasNoTrans,
	    (flags & MATRIX_B_T) ? CblasTrans : CblasNoTrans,
	    a_rows, b_columns, a_columns,
	    1.0,
	    vpu_addr_to_ptr(&a->values), a->columns,
	    vpu_addr_to_ptr(&b->values), b->columns,
	    0.0,
	    vpu_addr_to_ptr(&c->values), c->columns
	);
	return 0;
}

/*
 * vec_cpu_sum: get the sum of values in the vector.
 *
 *	C = ∑ X
 */
static void
vec_cpu_sum(const vpu_addr_t *vx, size_t n, vpu_addr_t *vr)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	fpnum_t *r = vpu_addr_to_ptr(vr);
	fpnum_t xsum = 0;

	for (size_t i = 0; i < n; i++) {
		xsum += x[i];
	}
	*r = xsum;
}

/*
 * vec_cpu_addc_multc: add a scalar to the first vector and scale it,
 * storing the result in the second vector.  The two vectors may be the
 * same (in-place operation), but must not otherwise overlap.
 *
 *	Yᵢ = (Xᵢ + a) * b
 */
static void
vec_cpu_addc_multc(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n,
    fpnum_t a, fpnum_t b)
{
	const fpnum_t *x = vpu_addr_to_ptr(vx);
	fpnum_t *y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < n; i++) {
		y[i] = (x[i] + a) * b;
	}
}

/*
 * vec_cpu_multc_addc: scale the first vector and add a scalar, storing
 * the result in the second vector.  The two vectors may be the same
 * (in-place operation), but must not otherwise overlap.
 *
 *	Yᵢ = Xᵢ * a + b
 */
static void
vec_cpu_multc_addc(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n,
    fpnum_t a, fpnum_t b)
{
	const fpnum_t *x = vpu_addr_to_ptr(vx);
	fpnum_t *y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < n; i++) {
		y[i] = (x[i] * a) + b;
	}
}

/*
 * vec_cpu_mult: multiply two vectors and return the result in the third vector.
 *
 *	Z = X * Y
 *
 * Z must not alias with X or Y.  Use vec_cpu_xmult() to update X.
 */
static void
vec_cpu_mult(const vpu_addr_t *vx, const vpu_addr_t *vy,
    vpu_addr_t *vz, size_t n)
{
	const fpnum_t *x = vpu_addr_to_ptr(vx);
	const fpnum_t *y = vpu_addr_to_ptr(vy);
	fpnum_t * restrict z = vpu_addr_to_ptr(vz);

	for (size_t i = 0; i < n; i++) {
		z[i] = x[i] * y[i];
	}
}

/*
 * vec_cpu_xmult: in-place multiply vector X by the vector Y
 *
 *	X = X * Y
 */
static void
vec_cpu_xmult(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n)
{
	fpnum_t *x = vpu_addr_to_ptr(vx);
	const fpnum_t *y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < n; i++) {
		x[i] *= y[i];
	}
}

/*
 * vec_cpu_xadd: in-place add two vectors.
 *
 *	X = X + Y
 */
static void
vec_cpu_xadd(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	const fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < n; i++) {
		x[i] += y[i];
	}
}

/*
 * vec_cpu_xpow: in-place power function on vector.
 *
 *	X = Xᶜ
 */
static void
vec_cpu_xpow(vpu_addr_t *vx, size_t n, const fpnum_t c)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);

	for (size_t i = 0; i < n; i++) {
		x[i] = powf(x[i], c);
	}
}

/*
 * vec_cpu_xaddc: in-place add a scalar to the vector.
 *
 *	Xᵢ = Xᵢ + c
 */
static void
vec_cpu_xaddc(vpu_addr_t *vx, size_t n, fpnum_t c)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);

	for (size_t i = 0; i < n; i++) {
		x[i] += c;
	}
}

/*
 * vec_cpu_xmultc: in-place scale the vector i.e. multiply by a scalar.
 *
 * => BLAS SCAL operation: Xᵢ = Xᵢ * c
 */
static void
vec_cpu_xmultc(vpu_addr_t *vx, size_t n, fpnum_t c)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);

	for (size_t i = 0; i < n; i++) {
		x[i] *= c;
	}
}

/*
 * vec_cpu_xmult_addc: in-place increment the first vector by the scaled
 * values of the second vector.
 *
 * => BLAS AXPY operation: Xᵢ = Xᵢ + (Yᵢ * c)
 */
static void
vec_cpu_xmult_addc(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n, fpnum_t c)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	const fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < n; i++) {
		x[i] += (y[i] * c);
	}
}

/*
 * vec_cpu_xaddc_div: in-place divide the first vector by the incremented
 * values of the second vector.
 *
 *	Xᵢ = Xᵢ / (Yᵢ + c)
 */
static void
vec_cpu_xaddc_div(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n, fpnum_t c)
{
	fpnum_t * restrict x = vpu_addr_to_ptr(vx);
	const fpnum_t * restrict y = vpu_addr_to_ptr(vy);

	for (size_t i = 0; i < n; i++) {
		x[i] /= (y[i] + c);
	}
}

static void __constructor_p(1000)
vec_cpu_ops_register(void)
{
	static const vec_ops_t vec_cpu_ops = {
		.init		= vec_cpu_init,
		.copy		= vec_cpu_copy,
		.matmul		= vec_cpu_matmul,
		.sum		= vec_cpu_sum,
		.addc_multc	= vec_cpu_addc_multc,
		.mult		= vec_cpu_mult,
		.multc_addc	= vec_cpu_multc_addc,
		.xmult		= vec_cpu_xmult,
		.xadd		= vec_cpu_xadd,
		.xpow		= vec_cpu_xpow,
		.xaddc		= vec_cpu_xaddc,
		.xmultc		= vec_cpu_xmultc,
		.xmult_addc	= vec_cpu_xmult_addc,
		.xaddc_div	= vec_cpu_xaddc_div,
	};
	vpu_register_ops(VPU_CPU, V_VECTOR_OPS, &vec_cpu_ops, NULL);
}
