/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Initialization of the weights using one of the standard methods.
 *
 * Note: just use memory-mapping, as this is infrequent and therefore
 * not performance sensitive operation.
 */

#include <stddef.h>
#include <math.h>

#include "tensor.h"
#include "layerops.h"
#include "mathsubr.h"

static void
uniform_rnd_init(vpu_addr_t *vx, size_t n, float a, const float b)
{
	fpnum_t *x = vpu_mem_map(vx, VPU_WRONLY);

	for (size_t i = 0; i < n; i++) {
		x[i] = random_from_range(a, b);
	}
	vpu_mem_unmap(vx, x);
}

static void
normal_rnd_init(vpu_addr_t *vx, size_t n, float mean, float stddev)
{
	fpnum_t *x = vpu_mem_map(vx, VPU_WRONLY);

	for (size_t i = 0; i < n; i++) {
		x[i] = normal_distribution(mean, stddev);
	}
	vpu_mem_unmap(vx, x);
}

/*
 * Weight initialization formula optimized for non-linear activations,
 * such as ReLU and its variations.  Known as He or Kaiming initialization.
 *
 * Reference:
 *
 *	Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun, (2015),
 *	"Delving Deep into Rectifiers: Surpassing Human-Level Performance
 *	on ImageNet Classification". https://arxiv.org/abs/1502.01852
 */
void
he_normal_init(vpu_addr_t *vx, const size_t n,
    const tensor_dims_t *in, const tensor_dims_t *)
{
	const size_t n_in = in->nchan * in->height * in->width;
	const fpnum_t stddev = sqrtf(2.0 / n_in);
	normal_rnd_init(vx, n, 0, stddev);
}

/*
 * Weight initialization formula for linear activations, e.g. sigmoid.
 * Known as Glorot or Xavier initialization.
 *
 * Reference:
 *
 *	Xavier Glorot, Yoshua Bengio, (2010), "Understanding the
 *	difficulty of training deep feedforward neural networks".
 *	https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf
 */
void
glorot_uniform_init(vpu_addr_t *vx, const size_t n,
    const tensor_dims_t *in, const tensor_dims_t *out)
{
	const size_t n_in = in->nchan * in->height * in->width;
	const size_t n_out = out->nchan * out->height * out->width;
	const fpnum_t m = sqrtf(6.0) / sqrtf(n_in + n_out);
	uniform_rnd_init(vx, n, -m, m);
}
