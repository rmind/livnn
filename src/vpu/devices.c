/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * VPU device list.  An abstraction to list and select a VPU device.
 */

#include <stdio.h>
#include <stdlib.h>

#include "vpu_impl.h"
#include "vpu_opencl_impl.h"
#include "deque.h"

struct vpu_devlist {
	deque_t *	devices;
};

vpu_devlist_t *
vpu_devlist_get(void)
{
	vpu_devlist_t *devlist;

	if ((devlist = calloc(1, sizeof(vpu_devlist_t))) == NULL) {
		return NULL;
	}
	if ((devlist->devices = deque_create(0)) == NULL) {
		free(devlist);
		return NULL;
	}
	// Get devices from each implementation.
	for (unsigned i = 0; i < VPU_TYPE_COUNT; i++) {
		const vpu_impl_ops_t *vpu_impl = vpu_get_impl(i);

		if (vpu_impl && vpu_impl->get_devices) {
			/*
			 * Note: we ignore the error, as failures should
			 * not prevent other devices from being available.
			 */
			(void)vpu_impl->get_devices(devlist->devices);
		}
	}
	return devlist;
}

vpu_device_t *
vpu_devlist_iter(vpu_devlist_t *devlist, unsigned i)
{
	deque_t *devices = devlist->devices;
	return (i < deque_count(devices)) ? deque_get(devices, i) : NULL;
}

void
vpu_devlist_release(vpu_devlist_t *devlist)
{
	vpu_device_t *vdev;

	if (devlist->devices) {
		while ((vdev = deque_pop_front(devlist->devices)) != NULL) {
			vpu_device_free(vdev);
		}
		deque_destroy(devlist->devices);
	}
	free(devlist);
}

void
vpu_device_free(vpu_device_t *vdev)
{
	free(vdev->impl_id);
	free(vdev->name);
	free(vdev->vendor);
	free(vdev->version);
	free(vdev);
}

void
vpu_device_print(const vpu_device_t *vdev, FILE *fp)
{
	fprintf(fp, "%u. %s", vdev->num, vdev->name);
	if (vdev->vendor)
		fprintf(fp, " (%s)", vdev->vendor);
	if (vdev->compute_units)
		fprintf(fp, ", %u units", vdev->compute_units);
	if (vdev->clock_freq)
		fprintf(fp, ", %.1f GHz", (float)vdev->clock_freq / 1000);
	if (vdev->mem_size)
		fprintf(fp, ", %zu GB", vdev->mem_size / 1024 / 1024 / 1024);
	if (vdev->version)
		fprintf(fp, ", version %s", vdev->version);
	fputs("\n", fp);
}
