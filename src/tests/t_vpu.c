/*
 * Unit tests: VPU operations.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <err.h>

#include "vpu_opencl_impl.h"
#include "helpers.h"

static const char prog[] = {
	"kernel void test_func(global float *x, unsigned x_off, float c)"
	"{ size_t i = get_global_id(0); x[i + x_off] = i + c; }"
};

static const char *kernels[] = {
	"test_func",
	NULL,
};

static void
print_devices(void)
{
	vpu_devlist_t *devlist = vpu_devlist_get();
	vpu_device_t *vdev;
	unsigned i = 0;

	while ((vdev = vpu_devlist_iter(devlist, i++)) != NULL) {
		vpu_device_print(vdev, stdout);
	}
	vpu_devlist_release(devlist);
}

static void
run_gpu_tests(vpu_t *vpu)
{
	static const float expected_result[] = {
		0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0
	};
	static vpu_op_t *vec_ops[__arraycount(kernels) - 1];
	constexpr size_t n = 8;
	float result[n] = { 0 };
	vpu_mem_t *xobj;
	vpu_addr_t x;
	int ret;

	if (vpu_opencl_load(vpu, prog, sizeof(prog), kernels, vec_ops) == -1) {
		errx(EXIT_FAILURE, "vpu_opencl_load: %s", vpu_errmsg());
	}

	xobj = vpu_mem_alloc(n * sizeof(float), VPU_RDWR);
	TASSERT(xobj);
	x = vpu_mem_addr(xobj);

	if (vpu_opencl_run(vec_ops[0], "pf", n, &x, 2) == -1) {
		errx(EXIT_FAILURE, "vpu_opencl_run: %s", vpu_errmsg());
	}
	vpu_sync();

	ret = vpu_mem_copyout(&x, result, n * sizeof(float));
	TASSERT(ret == 0);
	vpu_sync();

	TASSERT(validate_vec_eq(&x, expected_result, n));
	vpu_mem_free(x.obj);
}

int
main(void)
{
	vpu_t *vpu;

	print_devices();
	if ((vpu = vpu_create(1)) == NULL) {
		fputs("WARNING: No GPU detected\n", stderr);
		return 0;
	}
	vpu_set(vpu);
	run_gpu_tests(vpu);
	vpu_set(NULL);
	puts("OK");
	return 0;
}
