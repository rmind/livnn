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

static vpu_device_t *
opencl_device_create(cl_device_id dev_id, const char *vendor)
{
	vpu_device_t *vdev;
	size_t len;

	if ((vdev = calloc(1, sizeof(vpu_device_t))) == NULL) {
		return NULL;
	}
	vdev->type = VPU_GPU_OPENCL;
	if ((vdev->impl_id = malloc(sizeof(cl_device_id))) == NULL) {
		vpu_device_free(vdev);
		return NULL;
	}
	memcpy(vdev->impl_id, &dev_id, sizeof(cl_device_id));

	/*
	 * Device name.  Note: once we have the name, don't throw an
	 * error if any of the remaining parameters fail.
	 */
	clGetDeviceInfo(dev_id, CL_DEVICE_NAME, 0, NULL, &len);
	if ((vdev->name = calloc(1, len)) == NULL) {
		vpu_device_free(vdev);
		return NULL;
	}
	clGetDeviceInfo(dev_id, CL_DEVICE_NAME, len, vdev->name, NULL);
	if ((vdev->vendor = strdup(vendor)) == NULL) {
		goto out;
	}

	/*
	 * Device version
	 */
	clGetDeviceInfo(dev_id, CL_DEVICE_VERSION, 0, NULL, &len);
	if ((vdev->version = calloc(1, len)) == NULL) {
		goto out;
	}
	clGetDeviceInfo(dev_id, CL_DEVICE_VERSION, len, vdev->version, NULL);

	/*
	 * Compute units, clock frequency and global memory size.
	 */
	clGetDeviceInfo(dev_id, CL_DEVICE_MAX_COMPUTE_UNITS,
	    sizeof(unsigned), &vdev->compute_units, NULL);
	clGetDeviceInfo(dev_id, CL_DEVICE_MAX_CLOCK_FREQUENCY,
	    sizeof(unsigned), &vdev->clock_freq, NULL);
	clGetDeviceInfo(dev_id, CL_DEVICE_GLOBAL_MEM_SIZE,
	    sizeof(unsigned long), &vdev->mem_size, NULL);
out:
	return vdev;
}

int
vpu_opencl_get_devices(deque_t *devs)
{
	cl_uint platform_count;
	cl_platform_id *platforms;
	int ret = -1;

	/*
	 * Get the platform count, allocate entries and retrieve each.
	 */
	if (clGetPlatformIDs(0, NULL, &platform_count) != CL_SUCCESS) {
		return -1;
	}
	platforms = calloc(platform_count, sizeof(cl_platform_id));
	if (platforms == NULL) {
		return -1;
	}
	if (clGetPlatformIDs(platform_count, platforms, NULL) != CL_SUCCESS) {
		goto err;
	}

	for (unsigned i = 0; i < platform_count; i++) {
		cl_platform_id platform = platforms[i];
		cl_device_id *devices;
		cl_uint device_count;
		char vendor[128];

		/* Get the vendor name. */
		clGetPlatformInfo(platform, CL_PLATFORM_VENDOR,
		    sizeof(vendor), vendor, NULL);
		vendor[sizeof(vendor) - 1] = '\0';

		/*
		 * Get all devices ..
		 */
		clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL,
		    0, NULL, &device_count);
		devices = calloc(device_count, sizeof(cl_device_id));
		if (devices == NULL) {
			goto err;
		}
		clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL,
		    device_count, devices, NULL);

		for (unsigned m = 0; m < device_count; m++) {
			vpu_device_t *vdev;

			vdev = opencl_device_create(devices[m], vendor);
			if (vdev == NULL) {
				/*
				 * The other devices may still be usable.
				 * Let the caller decide what to do with
				 * the already added devices.
				 */
				free(devices);
				goto err;
			}
			vdev->num = deque_count(devs);
			deque_push(devs, vdev);
		}
		free(devices);
	}
	ret = deque_check_error(devs, false) ? -1 : 0;
err:
	free(platforms);
	return ret;
}
