/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef _VPU_H_
#define _VPU_H_

#include <stdio.h>
#include <stddef.h>

/*
 * VPU devices.
 */

struct vpu_device;
typedef struct vpu_device vpu_device_t;

struct vpu_devlist;
typedef struct vpu_devlist vpu_devlist_t;

vpu_devlist_t *	vpu_devlist_get(void);
void		vpu_devlist_release(vpu_devlist_t *);
vpu_device_t *	vpu_devlist_iter(vpu_devlist_t *, unsigned);
void		vpu_device_print(const vpu_device_t *, FILE *);

/*
 * VPU -- the compute units.
 */

struct vpu;
typedef struct vpu vpu_t;

// Host CPU is the first device and always available device.
#define	VPU_DEV_HOST	0

vpu_t *	vpu_create(unsigned);
int	vpu_set(vpu_t *);

void	vpu_flush(void);
int	vpu_sync(void);

const char *vpu_errmsg(void);

/*
 * VPU memory objects and references.
 */

struct vpu_mem;
typedef struct vpu_mem vpu_mem_t;

typedef struct {
	/*
	 * WARNING: Use vpu_mem_addr() and vpu_mem_addr_at() only.
	 * Offset is in bytes.
	 */
	vpu_mem_t *	obj;
	size_t		off;
} vpu_addr_t;

vpu_addr_t	vpu_mem_addr(vpu_mem_t *);
vpu_addr_t	vpu_mem_addr_at(const vpu_addr_t *, size_t);

/*
 * VPU memory mapping.
 */

#define	VPU_RDONLY	(1U << 0)
#define	VPU_WRONLY	(1U << 1)
#define	VPU_RDWR	(VPU_RDONLY | VPU_WRONLY)

vpu_mem_t *	vpu_mem_alloc(size_t, unsigned);
void		vpu_mem_free(vpu_mem_t *);

int		vpu_mem_copyin(const void *, vpu_addr_t *, size_t);
int		vpu_mem_copyout(const vpu_addr_t *, void *, size_t);

void *		vpu_mem_map(vpu_addr_t *, unsigned);
void		vpu_mem_unmap(vpu_addr_t *, void *);

#endif
