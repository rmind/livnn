/*
 * This code is in the public domain.
 */

/*
 * Wrappers for the vector operations.
 *
 * Please refer to the vector_cpu.c for comments.
 */

#define	_VEC_IMPL_PRIVATE
#include "vector.h"
#include "vpu_impl.h"
#include "mathsubr.h"
#include "utils.h"

void
vec_init(vpu_addr_t *vx, const fpnum_t c, size_t n)
{
	vec_init_range(vx, c, 0, n);
}

void
vec_init_range(vpu_addr_t *vx, const fpnum_t c, size_t off, size_t n)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->init(vx, c, off, n);
}

void
vec_copy(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->copy(vx, vy, n);
}

int
vec_matmul(const matrix_t *a, const matrix_t *b, matrix_t *c, unsigned flags)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	return ops->matmul(a, b, c, flags);
}

void
vec_sum(const vpu_addr_t *vx, size_t n, vpu_addr_t *result)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->sum(vx, n, result);
}

void
vec_addc_multc(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n,
    fpnum_t a, fpnum_t b)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->addc_multc(vx, vy, n, a, b);
}

void
vec_multc_addc(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n,
    fpnum_t a, fpnum_t b)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->multc_addc(vx, vy, n, a, b);
}

void
vec_mult(const vpu_addr_t *vx, const vpu_addr_t *vy,
    vpu_addr_t *vz, size_t n)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->mult(vx, vy, vz, n);
}

void
vec_xmult(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->xmult(vx, vy, n);
}

void
vec_xadd(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->xadd(vx, vy, n);
}

void
vec_xpow(vpu_addr_t *vx, size_t n, const fpnum_t c)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->xpow(vx, n, c);
}

void
vec_xaddc(vpu_addr_t *vx, size_t n, fpnum_t c)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->xaddc(vx, n, c);
}

void
vec_xmultc(vpu_addr_t *vx, size_t n, fpnum_t c)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->xmultc(vx, n, c);
}

void
vec_xmult_addc(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n, fpnum_t c)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->xmult_addc(vx, vy, n, c);
}

void
vec_xaddc_div(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n, fpnum_t c)
{
	const vec_ops_t *ops = vpu_get_ops(V_VECTOR_OPS);
	ops->xaddc_div(vx, vy, n, c);
}

void
vec_print(const char *s, const vpu_addr_t *vx, size_t n)
{
	const fpnum_t *x = vpu_mem_map(__UNCONST(vx), VPU_RDONLY);
	fpnum_print(s, x, n);
	vpu_mem_unmap(__UNCONST(vx), __UNCONST(x));
}
