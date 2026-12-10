/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vpu_opencl_impl.h"
#include "deque.h"
#include "utils.h"

static void *	vpu_opencl_create(vpu_t *, const vpu_device_t *);
static void	vpu_opencl_destroy(void *);

vpu_opencl_t *
vpu_get_opencl(void)
{
	vpu_t *vpu = vpu_get(VPU_GPU_OPENCL);
	ASSERT(vpu && vpu->impl_ctx);
	return vpu->impl_ctx;
}

static void *
vpu_opencl_create(vpu_t *vpu, const vpu_device_t *vdev)
{
	vpu_opencl_t *vcl;

	ASSERT(vdev->type == VPU_GPU_OPENCL);
	ASSERT(vdev->impl_id);

	/*
	 * Create OpenCL VPU object, associated with a device and programs.
	 */
	if ((vcl = calloc(1, sizeof(vpu_opencl_t))) == NULL) {
		return NULL;
	}
	vcl->vpu = vpu;
	memcpy(&vcl->dev_id, vdev->impl_id, sizeof(cl_device_id));

	if ((vcl->programs = deque_create(0)) == NULL) {
		goto err;
	}

	/*
	 * OpenCL context and command queue.
	 */
	if ((vcl->cl_ctx = clCreateContext(NULL, 1, &vcl->dev_id,
	    NULL, NULL, &vcl->cl_errcode)) == NULL) {
		goto err;
	}
	vcl->cl_cmdq = clCreateCommandQueue(vcl->cl_ctx,
	    vcl->dev_id, 0, &vcl->cl_errcode);
	if (vcl->cl_cmdq == NULL) {
		goto err;
	}
	return vcl;
err:
	vpu_opencl_destroy(vcl);
	return NULL;
}

static void
vpu_opencl_destroy(void *ctx)
{
	vpu_opencl_t *vcl = ctx;

	/*
	 * Flush and release the command queue as well as context.
	 */
	if (vcl->cl_cmdq) {
		clFlush(vcl->cl_cmdq);
		clReleaseCommandQueue(vcl->cl_cmdq);
	}
	if (vcl->cl_ctx) {
		clReleaseContext(vcl->cl_ctx);
	}

	/*
	 * Release all device contexts.
	 */
	if (vcl->programs) {
		vpu_prog_t *vpu_prog;

		while ((vpu_prog = deque_pop_front(vcl->programs)) != NULL) {
			vpu_opencl_program_free(vpu_prog);
		}
		deque_destroy(vcl->programs);
	}
	free(vcl->cl_errmsg);
	free(vcl);
}

static void
vpu_opencl_flush(void *ctx)
{
	vpu_opencl_t *vcl = ctx;
	clFlush(vcl->cl_cmdq);
}

static int
vpu_opencl_sync(void *ctx)
{
	vpu_opencl_t *vcl = ctx;

	if (clFinish(vcl->cl_cmdq) != CL_SUCCESS) {
		return -1;
	}
	return vcl->cl_errcode ? -1 : 0;
}

static const char *
vpu_opencl_errmsg(void *ctx)
{
	vpu_opencl_t *vcl = ctx;

	switch (vcl->cl_errcode) {
	case CL_INVALID_VALUE:
		return "invalid value or parameter specified";
	case CL_INVALID_DEVICE:
	case CL_DEVICE_NOT_AVAILABLE:
		return "invalid, unsupported or unavailable GPU device";
	case CL_INVALID_ARG_SIZE:
		return "invalid kernel argument size";
	case CL_INVALID_KERNEL_ARGS:
		return "invalid kernel argument";
	default:
		break;
	}
	if (vcl->cl_errmsg) {
		return vcl->cl_errmsg;
	}
	asprintf(&vcl->cl_errmsg, "OpenCL error code %d", vcl->cl_errcode);
	return vcl->cl_errmsg ? vcl->cl_errmsg : "unknown fatal OpenCL error";
}

static void __constructor_p(1000)
vpu_opencl_impl_register(void)
{
	static const vpu_impl_ops_t vpu_opencl_ops = {
		.get_devices	= vpu_opencl_get_devices,
		.create		= vpu_opencl_create,
		.destroy	= vpu_opencl_destroy,
		.flush		= vpu_opencl_flush,
		.sync		= vpu_opencl_sync,
		.get_errmsg	= vpu_opencl_errmsg,
	};
	vpu_register_impl(VPU_GPU_OPENCL, &vpu_opencl_ops);
}
