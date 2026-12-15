/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * OpenCL program loading (compilation & linking) and kernel execution.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>

#include "vpu_opencl_impl.h"
#include "utils.h"

struct vpu_op {
	cl_kernel	kernel;
};

struct vpu_prog {
	cl_program	program;
	unsigned	nkernels;
	vpu_op_t	kernels[];
};

/*
 * vpu_opencl_load: load the program given its specification and return
 * an array of operations (structures abstracting the OpenCL kernels).
 * This involves compiling the OpenCL code.
 */
int
vpu_opencl_load(vpu_t *vpu, const char *source, size_t len,
    const char *kerns[], vpu_op_t **ops)
{
	vpu_opencl_t *vcl = vpu->impl_ctx;
	const char *opts = "-w -Werror";
	vpu_prog_t *vpu_prog = NULL;
	cl_program prog;
	unsigned n;

	/*
	 * Load the source code and build the program.
	 */
	if ((prog = clCreateProgramWithSource(vcl->cl_ctx, 1,
	    (const char **)(void *)&source, (const size_t *)&len,
	    &vcl->cl_errcode)) == NULL) {
		return -1;
	}

	if (clBuildProgram(prog, 1, &vcl->dev_id, opts,
	    NULL, NULL) != CL_SUCCESS) {
		size_t log_len = 0;

		// Get the size and allocate the buffer for error message.
		clGetProgramBuildInfo(prog, vcl->dev_id,
		    CL_PROGRAM_BUILD_LOG, 0, NULL, &log_len);

		free(vcl->cl_errmsg);

		if ((vcl->cl_errmsg = calloc(1, log_len)) != NULL) {
			// Report the compile errors.
			clGetProgramBuildInfo(prog, vcl->dev_id,
			    CL_PROGRAM_BUILD_LOG, log_len,
			    vcl->cl_errmsg, NULL);
		}
		app_dbgx("OpenCL compilation failed: %s", vcl->cl_errmsg);
		goto err;
	}

	/*
	 * Allocate the program structure with the kernels.
	 */
	n = 0;
	while (kerns[n]) {
		n++;
	}
	if ((vpu_prog = calloc(1, offsetof(vpu_prog_t, kernels[n]))) == NULL) {
		goto err;
	}
	vpu_prog->program = prog;
	vpu_prog->nkernels = n;

	/*
	 * Load the kernels.
	 */
	for (unsigned i = 0; i < n; i++) {
		vpu_op_t *op = &vpu_prog->kernels[i];

		if ((op->kernel = clCreateKernel(prog, kerns[i],
		    &vcl->cl_errcode)) == NULL) {
			vpu_opencl_program_free(vpu_prog);
			return -1;
		}
		ops[i] = op;
	}
	deque_push(vcl->programs, vpu_prog);
	return 0;
err:
	clReleaseProgram(prog);
	free(vpu_prog);
	return -1;
}

void
vpu_opencl_program_free(vpu_prog_t *prog)
{
	for (unsigned i = 0; i < prog->nkernels; i++) {
		vpu_op_t *op = &prog->kernels[i];

		if (op->kernel) {
			clReleaseKernel(op->kernel);
		}
	}
	clReleaseProgram(prog->program);
	free(prog);
}

/*
 * vpu_opencl_run: execute a given operation on VPU; in OpenCL, this means
 * enqueue the kernel to be executed on the target GPU.
 */
int
vpu_opencl_run(const vpu_op_t *op, const char *fmt, size_t n, ...)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	unsigned i;
	va_list ap;
	int err;

	// If no data, just return.
	if (n == 0) {
		return 0;
	}

	err = 0;
	i = 0;

	va_start(ap, n);
	while (*fmt) {
		vpu_addr_t *vm;
		uint64_t d;
		uint32_t u;
		unsigned off;
		float f;

		switch(*fmt) {
		case 'p':  // VPU / GPU memory object of at least n floats.
		case 'P':  // Any size (diagnostic-only difference)
			vm = va_arg(ap, vpu_addr_t *);
			vpu_addr_verify(vm,
			    (*fmt == 'p') ? n * sizeof(float) : 0);
			off = vm->off / sizeof(float);

			err = clSetKernelArg(op->kernel, i++,
			    sizeof(cl_mem), &vm->obj->memobj);
			err |= clSetKernelArg(op->kernel, i++,
			    sizeof(unsigned), &off);
			break;
		case 'f':  // double
			f = (float)va_arg(ap, double);
			err = clSetKernelArg(op->kernel, i++, sizeof(f), &f);
			break;
		case 'u':  // uint32_t
			u = va_arg(ap, uint32_t);
			err = clSetKernelArg(op->kernel, i++, sizeof(u), &u);
			break;
		case 'd':  // int64_t
			d = va_arg(ap, int64_t);
			err = clSetKernelArg(op->kernel, i++, sizeof(d), &d);
			break;
		default:
			// Invalid directive.
			err = CL_INVALID_VALUE;
			break;
		}
		if (err) {
			va_end(ap);
			vcl->cl_errcode = err;
			return -1;
		}
		fmt++;
	}
	va_end(ap);

	vcl->cl_errcode = clEnqueueNDRangeKernel(vcl->cl_cmdq, op->kernel,
	    1, NULL, &n, NULL, 0, NULL, NULL);
	return (vcl->cl_errcode == CL_SUCCESS) ? 0 : -1;
}
