/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef _VPU_CPU_IMPL_H_
#define _VPU_CPU_IMPL_H_

#include "tensor.h"
#include "vpu_impl.h"
#include "utils.h"

/*
 * WARNING: These routines are applicable only for the VPU implementation
 * of the CPU memory model.
 */

static inline fpnum_t *
vpu_addr_to_ptr(const vpu_addr_t *vm)
{
	/*
	 * NOTE on ASSERT: While this may not necessarily always be
	 * the case, in practice we only access float values and it
	 * should be aligned.  The assert serves as a useful guard
	 * to catch an invalid offset.
	 */
	ASSERT(vm->off % sizeof(fpnum_t) == 0);
	return (fpnum_t *)((uintptr_t)vm->obj + vm->off);
}

#endif
