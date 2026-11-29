/*
 * Unit tests: matrices.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "matrix.h"
#include "vector.h"
#include "tensor.h"
#include "weights.h"
#include "utils.h"

#include "helpers.h"

static void
matrix_basic_test(void)
{
	static const fpnum_t mvals[2][3] = {
		{ 1, 2, 3 },
		{ 4, 5, 6 },
	};
	matrix_t *m;

	/*
	 * Basic matrix correctness.
	 */

	m = matrix_create(1, 1);
	matrix_zero(m);
	TASSERT(matrix_get(m, 0, 0) == 0);
	matrix_destroy(m);

	m = matrix_from_array(2, 3, VEC(mvals));
	TASSERT(m);
	TASSERT(matrix_get(m, 0, 0) == 1);
	TASSERT(matrix_get(m, 0, 1) == 2);
	TASSERT(matrix_get(m, 1, 1) == 5);
	TASSERT(matrix_get(m, 1, 2) == 6);
	matrix_destroy(m);
}

static vpu_addr_t
vec_to_vmem(const fpnum_t *v, size_t n)
{
	const size_t nbytes = n * sizeof(fpnum_t);
	vpu_mem_t *vobj = vpu_mem_alloc(nbytes, VPU_RDWR);
	vpu_addr_t vm = vpu_mem_addr(vobj);
	vpu_mem_copyin(v, &vm, nbytes);
	return vm;
}

static matrix_t *
alloc_matrix(const matrix_t *a, const matrix_t *b, unsigned flags)
{
	unsigned a_rows = a->rows, a_columns = a->columns;
	unsigned b_rows = b->rows, b_columns = b->columns;

	if (flags & MATRIX_A_T) {
	        SWAP(a_rows, a_columns);
	}
	if (flags & MATRIX_B_T) {
	        SWAP(b_rows, b_columns);
	}
	return matrix_create(a_rows, b_columns);
}

static void
dot_test(const fpnum_t *a_values, unsigned a_rows, unsigned a_columns,
    const fpnum_t *b_values, unsigned b_rows, unsigned b_columns,
    const fpnum_t *e_values, unsigned e_nbytes, unsigned flags)
{
	vpu_addr_t va = vec_to_vmem(a_values, a_rows * a_columns);
	vpu_addr_t vb = vec_to_vmem(b_values, b_rows * b_columns);
	const matrix_t a = {
		.rows = a_rows,
		.columns = a_columns,
		.values = va,
	};
	const matrix_t b = {
		.rows = b_rows,
		.columns = b_columns,
		.values = vb,
	};
	matrix_t *c;

	c = alloc_matrix(&a, &b, flags);
	TASSERT(c != NULL);
	vec_matmul(&a, &b, c, flags);

	switch (flags) {
	case MATRIX_DEF:
		TASSERT(c->rows == a_rows);
		TASSERT(c->columns == b_columns);
		break;
	};

	TASSERT(matrix_size(c) == e_nbytes / sizeof(fpnum_t));
	if (!validate_vec_eq(&c->values, e_values, matrix_size(c))) {
		matrix_print("result matrix: ", c);
		abort();
	}

	matrix_destroy(c);

	vpu_mem_free(va.obj);
	vpu_mem_free(vb.obj);
}

static void
matrix_dot_test_case_1(void)
{
	static const fpnum_t a[4][3] = {
		{ 1, 0, 1 },
		{ 2, 1, 1 },
		{ 0, 1, 1 },
		{ 1, 1, 2 },
	};
	static const fpnum_t b[3][3] = {
		{ 1, 2, 1 },
		{ 2, 3, 1 },
		{ 4, 2, 2 },
	};
	static const fpnum_t c[4][3] = {
		{  5, 4, 3 },
		{  8, 9, 5 },
		{  6, 5, 3 },
		{ 11, 9, 6 },
	};

	dot_test(VEC(a), 4, 3, VEC(b), 3, 3, VEC(c), sizeof(c), MATRIX_DEF);
}

static void
matrix_dot_test_case_2(void)
{
	static const fpnum_t a[2][3] = {
		{ 0, 1, 2 },
		{ 3, 4, 0 },
	};
	static const fpnum_t b[3][2] = {
		{ 1, 2 },
		{ 2, 1 },
		{ 3, 0 },
	};
	static const fpnum_t c[2][2] = {
		{  8,  1 },
		{ 11, 10 },
	};

	dot_test(VEC(a), 2, 3, VEC(b), 3, 2, VEC(c), sizeof(c), MATRIX_DEF);
}

static void
matrix_dot_test_case_3(void)
{
	static const fpnum_t a[2][3] = {
		{ 0, 1, 2 },
		{ 3, 4, 5 },
	};
	static const fpnum_t b[2][4] = {
		{ 0, 1, 2, 3 },
		{ 4, 5, 6, 7 },
	};
	static const fpnum_t c[3][4] = {
		{ 12, 15, 18, 21 },
		{ 16, 21, 26, 31 },
		{ 20, 27, 34, 41 },
	};

	dot_test(VEC(a), 2, 3, VEC(b), 2, 4, VEC(c), sizeof(c), MATRIX_A_T);
}

int
main(void)
{
	matrix_basic_test();
	matrix_dot_test_case_1();
	matrix_dot_test_case_2();
	matrix_dot_test_case_3();
	puts("OK");
	return 0;
}
