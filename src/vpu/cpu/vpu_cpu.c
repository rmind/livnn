/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdlib.h>
#include <string.h>
#include <errno.h>

#include "vpu_impl.h"
#include "utils.h"

static int
cpu_get_devices(deque_t *devs)
{
	const char *host_cpu = "Host CPU";
	vpu_device_t *vdev;

	if ((vdev = calloc(1, sizeof(vpu_device_t))) == NULL) {
		return -1;
	}
	vdev->num = VPU_DEV_HOST;
	if ((vdev->name = strdup(host_cpu)) == NULL) {
		free(vdev);
		return -1;
	}
	deque_push(devs, vdev);
	ASSERT(deque_get(devs, 0) == vdev);  // CPU must be the first
	return 0;
}

static void *
vpu_cpu_create(vpu_t *vpu, const vpu_device_t *vdev __unused)
{
	ASSERT(vdev->type == VPU_CPU);
	ASSERT(vdev->num == VPU_DEV_HOST);
	ASSERT(vdev->impl_id == NULL);
	return vpu;
}

static void
vpu_cpu_destroy(void *)
{
	// Nothing to do
}

static void
vpu_cpu_flush(void *)
{
	// Nothing to do
}

static int
vpu_cpu_sync(void *)
{
	// Nothing to do
	return 0;
}

static const char *
vpu_cpu_errmsg(void *)
{
	return strerror(errno);
}

void
vpu_cpu_impl_register(void)
{
	/*
	 * Note: this will be called from the vpu_init() constructor,
	 * just in case we cannot guarantee the constructor order.
	 */
	static const vpu_impl_ops_t vpu_opencl_ops = {
		.get_devices	= cpu_get_devices,
		.create		= vpu_cpu_create,
		.destroy	= vpu_cpu_destroy,
		.flush		= vpu_cpu_flush,
		.sync		= vpu_cpu_sync,
		.get_errmsg	= vpu_cpu_errmsg,
	};
	vpu_register_impl(VPU_CPU, &vpu_opencl_ops);
}
