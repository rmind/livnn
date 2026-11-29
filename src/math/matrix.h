/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_MATRIX_H_
#define	_MATRIX_H_

#include "tensor.h"
#include "vpu.h"

#define	MATRIX_DEF		(0)		// default: no flags
#define	MATRIX_A_T		(1U << 0)	// transpose A
#define	MATRIX_B_T		(1U << 1)	// transpose B

typedef struct {
	unsigned	rows;		// M
	unsigned	columns;	// N
	vpu_addr_t	values;
	vpu_mem_t *	_memobj;	// optional
} matrix_t;

static inline unsigned
matrix_size(const matrix_t *m)
{
	return m->columns * m->rows;
}

matrix_t *	matrix_create(unsigned, unsigned);
matrix_t *	matrix_from_array(unsigned, unsigned, const fpnum_t *);
void		matrix_destroy(matrix_t *);

void		matrix_zero(matrix_t *);

fpnum_t		matrix_get(const matrix_t *, unsigned, unsigned);
void		matrix_set(matrix_t *, unsigned, unsigned, fpnum_t);

void		matrix_print(const char *, const matrix_t *);

#endif
