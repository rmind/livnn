/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_LAYEROPS_H_
#define	_LAYEROPS_H_

#include "tensor.h"
#include "vpu.h"

/*
 * Initialization of weights.
 */

void	lecun_normal_init(vpu_addr_t *, const size_t,
	    const size_t, const size_t);

void	he_normal_init(vpu_addr_t *, const size_t,
	    const size_t, const size_t);

void	glorot_uniform_init(vpu_addr_t *, const size_t,
	    const size_t, const size_t);

/*
 * Convolution/pooling layer transformations.
 */

unsigned calc_spatial_dim(unsigned, unsigned, unsigned, unsigned, unsigned);

unsigned tconv_calc_dim(unsigned, unsigned, unsigned, unsigned, unsigned);

void	im2col(tensor_t *, const unsigned, const unsigned,
	    const unsigned, const unsigned, tensor_t *);

void	col2im(tensor_t *, const unsigned, const unsigned,
	    const unsigned, const unsigned, tensor_t *);

#ifdef _IM2COL_IMPL_PRIVATE

/*
 * im2col/col2im operations structure (CPU or GPU implementation).
 */
typedef void (*im2col_func_t)(tensor_t *, const unsigned, const unsigned,
    const unsigned, const unsigned, tensor_t *);

typedef struct {
	im2col_func_t	im2col;
	im2col_func_t	col2im;
} im2col_ops_t;

void	im2col_check_dims(const tensor_t *, const unsigned, const unsigned,
	    const unsigned, const unsigned, const tensor_t *);

#endif

#ifdef _POOL_IMPL_PRIVATE

typedef struct {
	unsigned	kernel_size;
	unsigned	stride;
	unsigned	padding;
} pool_layer_t;

typedef struct {
	void	(*maxpool_forward)(const pool_layer_t *, tensor_t *, tensor_t *);
	void	(*maxpool_backward)(const pool_layer_t *, tensor_t *,
		    tensor_t *, tensor_t *);
	void	(*avgpool_forward)(const pool_layer_t *, tensor_t *, tensor_t *);
	void	(*avgpool_backward)(const pool_layer_t *, tensor_t *,
		    tensor_t *);
} pool_ops_t;

#endif

/*
 * Softmax and loss functions.
 */

fpnum_t	softmax(const fpnum_t * restrict, unsigned, fpnum_t * restrict);

fpnum_t	mean_squared_error(const fpnum_t * restrict, const fpnum_t * restrict,
	    const unsigned, fpnum_t * restrict);

fpnum_t	categorical_cross_entropy(const fpnum_t * restrict,
	    const fpnum_t * restrict, const unsigned, fpnum_t * restrict);

fpnum_t	binary_cross_entropy(const fpnum_t * restrict,
	    const fpnum_t * restrict, const unsigned, fpnum_t * restrict);

#endif
