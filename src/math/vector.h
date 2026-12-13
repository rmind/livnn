/*
* Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
* All rights reserved.
*
* Use is subject to license terms, as specified in the LICENSE file.
*/

#ifndef	_VECTOR_SUBR_H_
#define	_VECTOR_SUBR_H_

#include "matrix.h"
#include "vpu.h"

#ifdef _VEC_IMPL_PRIVATE

/*
 * Vector operations structure.
 */
typedef struct {
	void	(*init)(vpu_addr_t *, const fpnum_t, size_t, size_t);
	void	(*copy)(const vpu_addr_t *, vpu_addr_t *, size_t);
	int	(*matmul)(const matrix_t *, const matrix_t *,
		    matrix_t *, unsigned);
	void	(*sum)(const vpu_addr_t *, size_t, vpu_addr_t *);
	void	(*addc_multc)(const vpu_addr_t *, vpu_addr_t *,
		    size_t, fpnum_t, fpnum_t);
	void	(*multc_addc)(const vpu_addr_t *, vpu_addr_t *,
		    size_t, fpnum_t, fpnum_t);
	void	(*mult)(const vpu_addr_t *, const vpu_addr_t *,
		    vpu_addr_t *, size_t);
	void	(*xmult)(vpu_addr_t *, const vpu_addr_t *, size_t);
	void	(*xadd)(vpu_addr_t *, const vpu_addr_t *, size_t);
	void	(*xpow)(vpu_addr_t *, size_t, const fpnum_t);
	void	(*xaddc)(vpu_addr_t *, size_t, fpnum_t);
	void	(*xmultc)(vpu_addr_t *, size_t, fpnum_t);
	void	(*xmult_addc)(vpu_addr_t *, const vpu_addr_t *,
		    size_t, fpnum_t);
	void	(*xaddc_div)(vpu_addr_t *, const vpu_addr_t *,
		    size_t, fpnum_t);
} vec_ops_t;

#endif

/*
 * Vector functions.  See vector_cpu.c for details.
 */

void	vec_init(vpu_addr_t *, const fpnum_t, size_t);
void	vec_init_range(vpu_addr_t *, const fpnum_t, size_t, size_t);
void	vec_copy(const vpu_addr_t *, vpu_addr_t *, size_t);

int	vec_matmul(const matrix_t *, const matrix_t *, matrix_t *, unsigned);

void	vec_sum(const vpu_addr_t *, size_t, vpu_addr_t *);

void	vec_addc_multc(const vpu_addr_t *, vpu_addr_t *, size_t,
	    fpnum_t, fpnum_t);
void	vec_multc_addc(const vpu_addr_t *, vpu_addr_t *, size_t,
	    fpnum_t, fpnum_t);
void	vec_mult(const vpu_addr_t *, const vpu_addr_t *,
	    vpu_addr_t *, size_t);
void	vec_xmult(vpu_addr_t *, const vpu_addr_t *, size_t);

void	vec_xadd(vpu_addr_t *, const vpu_addr_t *, size_t);
void	vec_xpow(vpu_addr_t *, size_t, const fpnum_t);

void	vec_xaddc(vpu_addr_t *, size_t, fpnum_t);
void	vec_xmultc(vpu_addr_t *, size_t, fpnum_t);
void	vec_xmult_addc(vpu_addr_t *, const vpu_addr_t *, size_t, fpnum_t);
void	vec_xaddc_div(vpu_addr_t *, const vpu_addr_t *, size_t, fpnum_t);

void	vec_print(const char *, const vpu_addr_t *, size_t);

#endif
