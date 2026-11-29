/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_LIVNN_TENSOR_H_
#define	_LIVNN_TENSOR_H_

#include <stddef.h>
#include <stdbool.h>
#include <limits.h>
#include <float.h>

#if defined(__cplusplus)
extern "C" {
#endif

/*
 * Use 32-bit floating point.  There are arguments for using even smaller
 * precision; some references:
 *
 * - Suyog Gupta, Ankur Agrawal, Kailash Gopalakrishnan, Pritish Narayanan,
 *   (2015), "Deep Learning with Limited Numerical Precision".
 *   https://arxiv.org/pdf/1502.02551
 *
 * - Matthieu Courbariaux, Itay Hubara, Daniel Soudry, Ran El-Yaniv,
 *   Yoshua Bengio, (2016). "Binarized Neural Networks: Training Neural
 *   Networks with Weights and Activations Constrained to +1 or -1".
 *   https://arxiv.org/abs/1602.02830
 *
 * NOTE: C23 supports _Float16.  Experimenting with this would require
 * changes on the GPU memory representation (in OpenCL/CUDA, etc), e.g.
 * tensor_copyout(), tensor_copyin(), tensor_get_nbytes() and so on must
 * assume correct unit.
 */

typedef float fpnum_t;

#define	FPNUM_BITS	(32)

// Remember: FLT_MIN is not the same as -FLT_MAX.
#define	FPNUM_MIN	(-FLT_MAX)
#define	FPNUM_MAX	(FLT_MAX)

/*
 * Tensor dimensions (doesn't include the number of batches).
 */
typedef struct tensor_dim {
	unsigned	nchan;
	unsigned	height;
	unsigned	width;
} tensor_dims_t;

struct tensor;
typedef struct tensor tensor_t;

tensor_t *	tensor_create_n(unsigned, unsigned, unsigned, unsigned);
tensor_t *	tensor_create(unsigned, const tensor_dims_t *);
void		tensor_destroy(tensor_t *);

unsigned	tensor_get_dims(const tensor_t *, tensor_dims_t *);
size_t		tensor_get_nbytes(const tensor_t *);
size_t		tensor_get_size(const tensor_t *);

size_t		tensor_get_ivolume(const tensor_t *);
size_t		tensor_get_cvolume(const tensor_t *);

void		tensor_copyin(tensor_t *, const fpnum_t *);
void		tensor_copyout(tensor_t *, fpnum_t *);
void		tensor_copy_from(tensor_t *, const tensor_t *);

fpnum_t *	tensor_map_vals(tensor_t *);
void		tensor_map_release(tensor_t *);

int		tensor_set_batchsize(tensor_t *, unsigned);

bool		tensor_eq_dims(const tensor_dims_t *, const tensor_dims_t *);

#if defined(__cplusplus)
}
#endif

#endif
