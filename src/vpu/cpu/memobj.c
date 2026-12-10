/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vpu_impl.h"
#include "vpu_cpu_impl.h"
#include "utils.h"

#define	VPU_MEM_ALIGN	(16)	// 16-byte alignment

struct vpu_mem {
	unsigned _dummy;
};

static vpu_mem_t *
cpu_mem_alloc(size_t len, unsigned)
{
	void *vobj;

	if (posix_memalign(&vobj, VPU_MEM_ALIGN, len) != 0) {
		return NULL;
	}
	memset(vobj, 0, len);
	return vobj;
}

static void
cpu_mem_free(vpu_mem_t *vobj)
{
	ASSERT((uintptr_t)vobj % VPU_MEM_ALIGN == 0);
	free(vobj);
}

static int
cpu_mem_copyin(const void *buf, vpu_addr_t *vm, size_t len)
{
	void *vaddr = vpu_addr_to_ptr(vm);
	memcpy(vaddr, buf, len);
	return 0;
}

static int
cpu_mem_copyout(const vpu_addr_t *vm, void *buf, size_t len)
{
	const void *vaddr = vpu_addr_to_ptr(vm);
	memcpy(buf, vaddr, len);
	return 0;
}

static void *
cpu_mem_map(vpu_addr_t *vm, unsigned)
{
	return vpu_addr_to_ptr(vm);
}

static void
cpu_mem_unmap(vpu_addr_t *vm, void *addr)
{
	const void *vaddr = vpu_addr_to_ptr(vm);
	ASSERT(vaddr == addr);
	(void)addr; (void)vaddr;
}

static void __constructor_p(1000)
mem_cpu_ops_register(void)
{
	static const vpu_mem_ops_t mem_cpu_ops = {
		.alloc		= cpu_mem_alloc,
		.free		= cpu_mem_free,
		.copyin		= cpu_mem_copyin,
		.copyout	= cpu_mem_copyout,
		.map		= cpu_mem_map,
		.unmap		= cpu_mem_unmap,
	};
	vpu_register_ops(VPU_CPU, V_MEM_OPS, &mem_cpu_ops, NULL);
}
