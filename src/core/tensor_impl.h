/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_TENSOR_IMPL_H_
#define	_TENSOR_IMPL_H_

#include "tensor.h"
#include "vpu.h"

#if defined(_TENSOR_PRIVATE)

struct tensor {
	unsigned	batch_capacity : 16;
	unsigned	batch_size : 16;
	tensor_dims_t	dims;

	vpu_addr_t	base_addr;
	vpu_mem_t *	memobj;
	fpnum_t *	_values;

	unsigned	refcnt;
};

#endif

const tensor_dims_t *tensor_dims(const tensor_t *);

ssize_t		tensor_get_dim(const tensor_dims_t *, unsigned);
int		tensor_set_dim(tensor_dims_t *, unsigned, unsigned);

void		tensor_incref(tensor_t *);
void		tensor_decref(tensor_t *);

vpu_addr_t	tensor_get_vals(tensor_t *);
vpu_addr_t	tensor_get_item(tensor_t *, unsigned);
vpu_addr_t	tensor_get_chan(tensor_t *, unsigned, unsigned);

fpnum_t *	tensor_map_item(tensor_t *, unsigned);
fpnum_t *	tensor_map_chan(tensor_t *, unsigned, unsigned);

int		tensor_set_batchsize(tensor_t *, unsigned);

bool		tensor_eq_dims(const tensor_dims_t *, const tensor_dims_t *);
bool		tensor_is_zero(const tensor_dims_t *);

void		tensor_print(const char *, tensor_t *);

#endif
