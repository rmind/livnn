/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef _VPU_IMPL_H_
#define _VPU_IMPL_H_

#include "vpu.h"
#include "deque.h"

typedef enum {
	VPU_CPU		= 0,
	VPU_GPU_OPENCL,
	VPU_GPU_CUDA,
	VPU_TYPE_COUNT,
} vpu_type_t;

struct vpu_device {
	// Device type, number and implementation-specific identifier:
	vpu_type_t	type;
	unsigned	num;
	void *		impl_id;

	// Device name, vendor and version:
	char *		name;
	char *		vendor;
	char *		version;

	// Compute units (or cores), max. clock frequency, memory:
	unsigned	compute_units;
	unsigned	clock_freq;
	unsigned long	mem_size;
};

typedef struct {
	int		(*get_devices)(deque_t *);
	void *		(*create)(vpu_t *, const vpu_device_t *);
	void		(*destroy)(void *);
	void		(*flush)(void *);
	int		(*sync)(void *);
	const char *	(*get_errmsg)(void *);
} vpu_impl_ops_t;

void	vpu_register_impl(vpu_type_t, const vpu_impl_ops_t *);
void	vpu_cpu_impl_register(void);
const vpu_impl_ops_t *vpu_get_impl(vpu_type_t);

/*
 * VPU instance structure.
 */

struct vpu {
	vpu_type_t	type;
	const vpu_impl_ops_t *impl;
	void *		impl_ctx;
	const void **	vpu_ops;
};

vpu_t *	vpu_get(vpu_type_t);
void	vpu_device_free(vpu_device_t *);

/*
 * VPU memory operations -- internal implementation structure.
 */

typedef struct {
	vpu_mem_t *(*alloc)(size_t, unsigned);
	void	(*free)(vpu_mem_t *);
	int	(*copyin)(const void *, vpu_addr_t *, size_t);
	int	(*copyout)(const vpu_addr_t *, void *, size_t);
	void *	(*map)(vpu_addr_t *, unsigned);
	void	(*unmap)(vpu_addr_t *, void *);
} vpu_mem_ops_t;

/*
 * Pre-defined VPU operations.
 */

typedef enum {
	V_MEM_OPS	= 0,
	V_VECTOR_OPS	= 1,
	V_ACTIVATIONS	= 2,
	V_IM2COL_OPS	= 3,
	V_POOL_OPS	= 4,
	V_OPS_COUNT,
} vpu_ops_id_t;

void	vpu_register_ops(vpu_type_t, vpu_ops_id_t,
    const void *, int (*)(vpu_t *));

const void *vpu_get_ops(vpu_ops_id_t);

#endif
