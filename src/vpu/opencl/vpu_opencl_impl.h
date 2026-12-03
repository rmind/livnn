/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef _VPU_IMPL_OPENCL_H_
#define _VPU_IMPL_OPENCL_H_

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include "vpu_impl.h"
#include "deque.h"
#include "utils.h"

struct vpu_prog;
typedef struct vpu_prog vpu_prog_t;

struct vpu_mem {
	// Memory buffer and size in bytes.
	cl_mem		memobj;
	size_t		size;
};

static inline void
vpu_addr_verify(const vpu_addr_t *vm, size_t nbytes)
{
	const vpu_mem_t *mobj = vm->obj;

	ASSERT(nbytes <= mobj->size);
	ASSERT((size_t)vm->off < mobj->size);
	ASSERT((size_t)vm->off + nbytes <= mobj->size);
	(void)mobj; (void)nbytes;
}

typedef struct {
	vpu_t *		vpu;
	cl_device_id	dev_id;

	cl_context	cl_ctx;
	cl_command_queue cl_cmdq;
	deque_t *	programs;

	cl_int		cl_errcode;
	char *		cl_errmsg;
} vpu_opencl_t;

vpu_opencl_t *	vpu_get_opencl(void);
int		vpu_opencl_get_devices(deque_t *);

/*
 * Program loading and kernels (operations on GPU).
 */

struct vpu_op;
typedef struct vpu_op vpu_op_t;

int	vpu_opencl_load(vpu_t *, const char *, size_t, const char *[], vpu_op_t **);

int	vpu_opencl_run(const vpu_op_t *, const char *, size_t, ...);
void	vpu_opencl_program_free(vpu_prog_t *);

#endif
