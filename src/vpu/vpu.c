/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdlib.h>
#include <err.h>

#include "vpu_impl.h"
#include "utils.h"

typedef int (*vpu_ops_init_t)(vpu_t *);

static vpu_t *			global_vpu = NULL;
static const void *		vops_cpu[V_OPS_COUNT];
static const void *		vops_gpu_opencl[V_OPS_COUNT];
static vpu_ops_init_t		vops_gpu_init_funcs[V_OPS_COUNT];
static const vpu_impl_ops_t *	vpu_impl[VPU_TYPE_COUNT];

static void	vpu_destroy(vpu_t *);

/*
 * Register of the VPU implementations.
 */

void
vpu_register_impl(vpu_type_t type, const vpu_impl_ops_t *ops)
{
	ASSERT(type < VPU_TYPE_COUNT);
	ASSERT(vpu_impl[type] == NULL);
	vpu_impl[type] = ops;
}

const vpu_impl_ops_t *
vpu_get_impl(vpu_type_t type)
{
	ASSERT(type < VPU_TYPE_COUNT);
	return vpu_impl[type];
}

/*
 * Global VPU context.
 */

vpu_t *
vpu_create(unsigned dev_id)
{
	vpu_devlist_t *devlist;
	vpu_device_t *vdev;
	vpu_t *vpu;

	/*
	 * Get the device.
	 */
	if ((devlist = vpu_devlist_get()) == NULL) {
		return NULL;
	}
	if ((vdev = vpu_devlist_iter(devlist, dev_id)) == NULL) {
		vpu_devlist_release(devlist);
		return NULL;
	}

	/*
	 * Initialize the VPU implementation.
	 */
	if ((vpu = calloc(1, sizeof(vpu_t))) == NULL) {
		vpu_devlist_release(devlist);
		return NULL;
	}
	vpu->type = vdev->type;
	vpu->impl = vpu_impl[vpu->type];
	if ((vpu->impl_ctx = vpu->impl->create(vpu, vdev)) == NULL) {
		goto err;
	}
	switch (vpu->type) {
	case VPU_CPU:
		vpu->vpu_ops = vops_cpu;
		break;
	case VPU_GPU_OPENCL:
		vpu->vpu_ops = vops_gpu_opencl;
		for (unsigned i = 0; i < V_OPS_COUNT; i++) {
			vpu_ops_init_t init_func = vops_gpu_init_funcs[i];

			if (init_func && init_func(vpu) == -1) {
				goto err;
			}
		}
		break;
	default:
		goto err;
	}
	vpu_devlist_release(devlist);
	return vpu;
err:
	vpu_devlist_release(devlist);
	vpu_destroy(vpu);
	return NULL;
}

static void
vpu_destroy(vpu_t *vpu)
{
	vpu->impl->destroy(vpu->impl_ctx);
	free(vpu);
}

vpu_t *
vpu_get(vpu_type_t type __unused)
{
	ASSERT(type < VPU_TYPE_COUNT);
	ASSERT(global_vpu);
	ASSERT(global_vpu->type == type);
	return global_vpu;
}

int
vpu_set(vpu_t *vpu)
{
	if (global_vpu) {
		vpu_destroy(global_vpu);
	}
	global_vpu = vpu;
	return 0;
}

/*
 * VPU operations: interface to register and get the ops structure.
 */

void
vpu_register_ops(vpu_type_t type, vpu_ops_id_t id, const void *ops,
    int (*init_func)(vpu_t *))
{
	ASSERT(id < V_OPS_COUNT);

	switch (type) {
	case VPU_CPU:
		vops_cpu[id] = ops;
		ASSERT(init_func == NULL);
		break;
	case VPU_GPU_OPENCL:
		vops_gpu_opencl[id] = ops;
		vops_gpu_init_funcs[id] = init_func;
		break;
	default:
		abort();
	}
}

const void *
vpu_get_ops(vpu_ops_id_t id)
{
	vpu_t *vpu = global_vpu;
	ASSERT(global_vpu);
	ASSERT(id < V_OPS_COUNT);
	return vpu->vpu_ops[id];
}

/*
 * Wrappers for the VPU memory object and copy/map operations.
 */

vpu_mem_t *
vpu_mem_alloc(size_t len, unsigned flags)
{
	const vpu_mem_ops_t *ops = vpu_get_ops(V_MEM_OPS);
	return ops->alloc(len, flags);
}

void
vpu_mem_free(vpu_mem_t *vobj)
{
	const vpu_mem_ops_t *ops = vpu_get_ops(V_MEM_OPS);
	return ops->free(vobj);
}

int
vpu_mem_copyin(const void *buf, vpu_addr_t *vm, size_t len)
{
	const vpu_mem_ops_t *ops = vpu_get_ops(V_MEM_OPS);
	return ops->copyin(buf, vm, len);
}

int
vpu_mem_copyout(const vpu_addr_t *vm, void *buf, size_t len)
{
	const vpu_mem_ops_t *ops = vpu_get_ops(V_MEM_OPS);
	return ops->copyout(vm, buf, len);
}

void *
vpu_mem_map(vpu_addr_t *vm, unsigned flags)
{
	const vpu_mem_ops_t *ops = vpu_get_ops(V_MEM_OPS);
	return ops->map(vm, flags);
}

void
vpu_mem_unmap(vpu_addr_t *vm, void *addr)
{
	const vpu_mem_ops_t *ops = vpu_get_ops(V_MEM_OPS);
	return ops->unmap(vm, addr);
}

/*
 * VPU memory object addressing.
 */

vpu_addr_t
vpu_mem_addr(vpu_mem_t *vobj)
{
	ASSERT(vobj);
	return (vpu_addr_t){ .obj = vobj, .off = 0 };
}

/*
 * vpu_mem_addr_at: compute a new address at a given offset in float units.
 */
vpu_addr_t
vpu_mem_addr_at(const vpu_addr_t *vm, size_t n)
{
	ASSERT(vm->obj);
	return (vpu_addr_t){
		.obj = vm->obj,
		.off = vm->off + (n * sizeof(float)),
	};
}

/*
 * vpu_flush: dispatch all queued operations to the GPU; non-blocking.
 */
void
vpu_flush(void)
{
#if defined(DEBUG)
	/*
	 * In DEBUG mode: do NOT flush.
	 * This helps catch missing vpu_sync() calls.
	 */
#else
	vpu_t *vpu = global_vpu;
	ASSERT(vpu && vpu->impl && vpu->impl->sync);
	vpu->impl->flush(vpu->impl_ctx);
#endif
}

/*
 * vpu_sync: blocks until all operations dispatched for execution complete.
 *
 * => Returns an error on failure and, if any past error was seen.
 */
int
vpu_sync(void)
{
	vpu_t *vpu = global_vpu;
	ASSERT(vpu && vpu->impl && vpu->impl->sync);
	return vpu->impl->sync(vpu->impl_ctx);
}

const char *
vpu_errmsg(void)
{
	vpu_t *vpu = global_vpu;
	ASSERT(vpu && vpu->impl && vpu->impl->get_errmsg);
	return vpu->impl->get_errmsg(vpu->impl_ctx);
}

/*
 * Register the primary VPU -- the host CPU.
 */

static void __constructor_p(2000)
vpu_init(void)
{
	const char *s = getenv("LIVNN_VPU_DEVICE");
	unsigned dev_id = s ? atoi(s) : VPU_DEV_HOST;
	vpu_t *vpu;

	vpu_cpu_impl_register();
	if ((vpu = vpu_create(dev_id)) == NULL) {
		fprintf(stderr, "failed to initialize VPU device %u\n", dev_id);
		app_dbgx("failed to initialize VPU device %u", dev_id);
		vpu = vpu_create(VPU_DEV_HOST);
	}
	vpu_set(vpu);
}

static void __destructor
vpu_fini(void)
{
	vpu_set(NULL);  // will destroy
}
