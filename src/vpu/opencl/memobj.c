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
#include "utils.h"

static vpu_mem_t *
gpu_mem_alloc(size_t len, unsigned flags)
{
	static const cl_mem_flags mm2cl[] = {
		[VPU_RDONLY] = CL_MEM_READ_ONLY,
		[VPU_WRONLY] = CL_MEM_WRITE_ONLY,
		[VPU_RDWR] = CL_MEM_READ_WRITE,
	};
	vpu_opencl_t *vcl = vpu_get_opencl();
	const cl_mem_flags cl_flags = mm2cl[flags & VPU_RDWR];
	vpu_mem_t *vobj;

	if ((vobj = calloc(1, sizeof(vpu_mem_t))) == NULL) {
		return NULL;
	}
	vobj->size = len;

	if ((vobj->memobj = clCreateBuffer(vcl->cl_ctx, cl_flags,
	    len, NULL, &vcl->cl_errcode)) == NULL) {
		free(vobj);
		return NULL;
	}
	return vobj;
}

static void
gpu_mem_free(vpu_mem_t *vobj)
{
	clReleaseMemObject(vobj->memobj);
	free(vobj);
}

/*
 * gpu_mem_copyin: copy the memory from host memory to GPU memory.
 *
 * => Blocking operation; will wait for completion.
 */
static int
gpu_mem_copyin(const void *buf, vpu_addr_t *vm, size_t len)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	vpu_mem_t *vobj = vm->obj;

	vpu_addr_verify(vm, len);

	return clEnqueueWriteBuffer(vcl->cl_cmdq, vobj->memobj, CL_TRUE,
	    vm->off, len, buf, 0, NULL, NULL);
}

/*
 * gpu_mem_copyout: copy the memory from GPU memory to the host memory.
 *
 * => Blocking operation; will wait for completion.
 */
static int
gpu_mem_copyout(const vpu_addr_t *vm, void *buf, size_t len)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	vpu_mem_t *vobj = vm->obj;

	vpu_addr_verify(vm, len);

	return clEnqueueReadBuffer(vcl->cl_cmdq, vobj->memobj, CL_TRUE,
	    vm->off, len, buf, 0, NULL, NULL);
}

/*
 * gpu_mem_{map,unmap}: interface memory mapping GPU memory to host.
 *
 * => Blocking operations; will wait for completion.
 */

static void *
gpu_mem_map(vpu_addr_t *vm, unsigned flags)
{
	static const cl_map_flags mm2cl[] = {
		[VPU_RDONLY] = CL_MAP_READ,
		[VPU_WRONLY] = CL_MAP_WRITE,
		[VPU_RDWR] = CL_MAP_READ | CL_MAP_WRITE,
	};
	vpu_opencl_t *vcl = vpu_get_opencl();
	const cl_map_flags cl_flags = mm2cl[flags & VPU_RDWR];
	vpu_mem_t *vobj = vm->obj;
	void *addr;

	vpu_addr_verify(vm, 0);

	addr = clEnqueueMapBuffer(vcl->cl_cmdq, vobj->memobj, CL_TRUE,
	    cl_flags, 0, vobj->size, 0, NULL, NULL, NULL);
	return (void *)((uintptr_t)addr + vm->off);
}

static void
gpu_mem_unmap(vpu_addr_t *vm, void *addr)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	void *base_addr = (void *)((uintptr_t)addr - vm->off);
	vpu_mem_t *vobj = vm->obj;

	vpu_addr_verify(vm, 0);

	clEnqueueUnmapMemObject(vcl->cl_cmdq, vobj->memobj, base_addr,
	    0, NULL, NULL);
}

static void __constructor_p(1000)
mem_gpu_ops_register(void)
{
	static const vpu_mem_ops_t mem_cpu_ops = {
		.alloc		= gpu_mem_alloc,
		.free		= gpu_mem_free,
		.copyin		= gpu_mem_copyin,
		.copyout	= gpu_mem_copyout,
		.map		= gpu_mem_map,
		.unmap		= gpu_mem_unmap,
	};
	vpu_register_ops(VPU_GPU_OPENCL, V_MEM_OPS, &mem_cpu_ops, NULL);
}
