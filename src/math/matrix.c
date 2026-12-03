/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdlib.h>

#include "matrix.h"
#include "vector.h"
#include "utils.h"

/*
 * matrix_create: allocate a matrix of MxN size.
 */
matrix_t *
matrix_create(unsigned rows, unsigned columns)
{
	matrix_t *m;

	if ((m = calloc(1, sizeof(matrix_t))) == NULL) {
		return NULL;
	}
	m->rows = rows;
	m->columns = columns;
	m->_memobj = vpu_mem_alloc(rows * columns * sizeof(fpnum_t), VPU_RDWR);
	if (m->_memobj == NULL) {
		free(m);
		return NULL;
	}
	m->values = vpu_mem_addr(m->_memobj);
	return m;
}

matrix_t *
matrix_from_array(unsigned rows, unsigned columns, const fpnum_t *v)
{
	matrix_t *m;

	if ((m = matrix_create(rows, columns)) == NULL) {
		return NULL;
	}
	vpu_mem_copyin(v, &m->values, matrix_size(m) * sizeof(fpnum_t));
	return m;
}

void
matrix_destroy(matrix_t *m)
{
	if (m->_memobj) {
		vpu_mem_free(m->_memobj);
	}
	free(m);
}

void
matrix_zero(matrix_t *m)
{
	vec_init(&m->values, 0, matrix_size(m));
}

/*
 * Get the offset of x_i,j given i row and j column.
 * Note: we count from zero.
 */

static vpu_addr_t
matrix_get_off(const matrix_t *m, unsigned row, unsigned col)
{
	const size_t off = (m->columns * row) + col;
	return vpu_mem_addr_at(&m->values, off);
}

fpnum_t
matrix_get(const matrix_t *m, unsigned row, unsigned col)
{
	float x = 0;
	const vpu_addr_t vx = matrix_get_off(m, row, col);
	(void)vpu_mem_copyout(&vx, &x, sizeof(float));
	return x;
}

void
matrix_set(matrix_t *m, unsigned row, unsigned col, fpnum_t x)
{
	vpu_addr_t vx = matrix_get_off(m, row, col);
	(void)vpu_mem_copyin(&x, &vx, sizeof(float));
}

void
matrix_print(const char *s, const matrix_t *m)
{
	const unsigned indent = 4;

	printf("%*s// %ux%u %s\n    {\n", indent, "", m->rows, m->columns, s);
	for (unsigned i = 0; i < m->rows; i++) {
		printf("%*s{ ", indent * 2, "");
		for (unsigned j = 0; j < m->columns; j++) {
			printf("%6.10lf, ", (double)matrix_get(m, i, j));
		}
		printf(" },\n");
	}
	printf("%*s},\n", indent, "");
}
