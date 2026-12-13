/*
 * Unit tests: vector operations.
 * This code is in the public domain.
 */

#include <stdio.h>

#include "vector.h"
#include "helpers.h"

static const float X[] = {
	0.8,-0.7, 0.6,-0.5, 0.4,-0.3, 0.2,-0.1
};

static const float Y[] = {
	0.1, 0.2, 0.4, 0.8, 0.0, 0.3, 0.6, 0.9
};

static const float Z[] = {
	1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
};

static const unsigned N = __arraycount(X);

typedef void (*vec_test_func_t)(vpu_addr_t *, vpu_addr_t *, vpu_addr_t *);

static void
test_vec_init_copy(vpu_addr_t *, vpu_addr_t *y, vpu_addr_t *z)
{
	static const float expected_result[] = {
		0.1, 0.2, 0.4, 0.8, 0.0, 0.0, 1.0, 1.0
	};

	vec_copy(y, z, N - 2);

	*z = vpu_mem_addr_at(z, 2);
	vec_init_range(z, 0, 2, 2);

	*z = vpu_mem_addr(z->obj);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(z, expected_result, N));
}

static void
test_vec_sum(vpu_addr_t *x, vpu_addr_t *y, vpu_addr_t *z)
{
	static const float expected_result[] = { 0.4, 3.3 };

	vec_sum(x, N, z);

	*z = vpu_mem_addr_at(z, 1);
	vec_sum(y, N, z);

	*z = vpu_mem_addr(z->obj);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(z, expected_result, 2));
}

static void
test_vec_addc_multc(vpu_addr_t *x, vpu_addr_t *, vpu_addr_t *z)
{
	static const float expected_result[] = {
		1.2, -1.8, 0.8, -1.4, 0.4, -1.0, 0.0, -0.6
	};

	// Out-of-place: Z = (X + a) * b (X must remain unchanged).
	vec_addc_multc(x, z, N, -0.2, 2.0);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(z, expected_result, N));
	TASSERT(validate_vec_eq(x, X, N));

	// In-place: X = (X + a) * b.
	vec_addc_multc(x, x, N, -0.2, 2.0);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static void
test_vec_multc_addc(vpu_addr_t *x, vpu_addr_t *, vpu_addr_t *z)
{
	static const float expected_result[] = {
		0.3, -0.45, 0.2, -0.35, 0.1, -0.25, 0.0, -0.15
	};

	// Out-of-place: Z = X * a + b (X must remain unchanged).
	vec_multc_addc(x, z, N, 0.5, -0.1);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(z, expected_result, N));
	TASSERT(validate_vec_eq(x, X, N));

	// In-place: X = X * a + b.
	vec_multc_addc(x, x, N, 0.5, -0.1);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static void
test_vec_mult(vpu_addr_t *x, vpu_addr_t *y, vpu_addr_t *z)
{
	static const float expected_result[] = {
		0.08, -0.14, 0.24, -0.4, 0.0, -0.09, 0.12, -0.09
	};

	vec_mult(x, y, z, N);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(z, expected_result, N));

	vec_xmult(x, y, N);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static void
test_vec_xadd(vpu_addr_t *x, vpu_addr_t *y, vpu_addr_t *)
{
	static const float expected_result[] = {
		0.9, -0.5, 1.0, 0.3, 0.4, 0.0, 0.8, 0.8
	};

	vec_xadd(x, y, N);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static void
test_vec_xpow(vpu_addr_t *x, vpu_addr_t *, vpu_addr_t *)
{
	static const float expected_result_1[] = {
		0.64, 0.49, 0.36, 0.25, 0.16, 0.09, 0.04, 0.01
	};

	vec_xpow(x, N, 2);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result_1, N));
}

static void
test_vec_xaddc(vpu_addr_t *x, vpu_addr_t *, vpu_addr_t *)
{
	static const float expected_result[] = {
		0.3, -1.2, 0.1, -1.0, -0.1, -0.8, -0.3, -0.6
	};

	vec_xaddc(x, N, -0.5);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static void
test_vec_xmultc(vpu_addr_t *x, vpu_addr_t *, vpu_addr_t *)
{
	static const float expected_result[] = {
		0.4, -0.35, 0.3, -0.25, 0.2, -0.15, 0.1, -0.05
	};

	vec_xmultc(x, N, 0.5);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static void
test_vec_xmult_addc(vpu_addr_t *x, vpu_addr_t *y, vpu_addr_t *)
{
	static const float expected_result[] = {
		0.83, -0.64, 0.72, -0.26, 0.4, -0.21, 0.38, 0.17
	};

	vec_xmult_addc(x, y, N, 0.3);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static void
test_vec_xaddc_div(vpu_addr_t *x, vpu_addr_t *y, vpu_addr_t *)
{
	static const float expected_result[] = {
		2.0, -1.4, 0.857142, -0.454545,
		1.333333, -0.5, 0.222222, -0.083333
	};

	vec_xaddc_div(x, y, N, 0.3);
	TASSERT(vpu_sync() == 0 && validate_vec_eq(x, expected_result, N));
}

static vpu_addr_t
get_vmem_from_array(const float *x, size_t n)
{
	vpu_mem_t *vobj;
	vpu_addr_t vm;
	int ret;

	vobj = vpu_mem_alloc(n * sizeof(float), VPU_RDWR);
	TASSERT(vobj);

	vm = vpu_mem_addr(vobj);
	ret = vpu_mem_copyin(x, &vm, n * sizeof(float));
	TASSERT(ret == 0);

	vpu_sync();
	return vm;
}

static void
run_vec_tests(void)
{
	static const vec_test_func_t test_funcs[] = {
		test_vec_init_copy,
		test_vec_sum,
		test_vec_addc_multc,
		test_vec_multc_addc,
		test_vec_mult,
		test_vec_xadd,
		test_vec_xpow,
		test_vec_xaddc,
		test_vec_xmultc,
		test_vec_xmult_addc,
		test_vec_xaddc_div,
	};

	for (unsigned i = 0; i < __arraycount(test_funcs); i++) {
		vec_test_func_t test_func = test_funcs[i];
		vpu_addr_t x, y, z;

		x = get_vmem_from_array(X, N);
		y = get_vmem_from_array(Y, N);
		z = get_vmem_from_array(Z, N);

		test_func(&x, &y, &z);

		vpu_mem_free(x.obj);
		vpu_mem_free(y.obj);
		vpu_mem_free(z.obj);
	}
}

int
main(void)
{
	vpu_t *vpu;

	/*
	 * CPU.
	 */
	run_vec_tests();

	/*
	 * GPU.
	 */
	if ((vpu = vpu_create(1)) == NULL) {
		fputs("WARNING: No GPU detected\n", stderr);
		return 0;
	}
	vpu_set(vpu);
	run_vec_tests();

	puts("OK");
	return 0;
}
