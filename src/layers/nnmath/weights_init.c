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
uniform_rnd_init(vpu_addr_t *vw, size_t n, float a, const float b)
{
	fpnum_t *x = vpu_mem_map(vw, VPU_WRONLY);

	for (size_t i = 0; i < n; i++) {
		x[i] = random_from_range(a, b);
	}
	vpu_mem_unmap(vw, x);
}

static void
normal_rnd_init(vpu_addr_t *vw, size_t n, float mean, float stddev)
{
	fpnum_t *x = vpu_mem_map(vw, VPU_WRONLY);

	for (size_t i = 0; i < n; i++) {
		x[i] = normal_distribution(mean, stddev);
	}
	vpu_mem_unmap(vw, x);
}

/*
 * truncated_normal_rnd_init: as normal_rnd_init(), but re-draws any
 * sample falling outside of +-2 standard deviations, i.e. the samples
 * are from a normal distribution truncated to [mean - 2 * stddev,
 * mean + 2 * stddev].
 *
 * Note: unlike normal_distribution_from_range(), the caller-supplied
 * stddev is the actual (target) standard deviation of the untruncated
 * distribution the samples are drawn from, not re-derived from the
 * truncation bounds.
 */
static void
truncated_normal_rnd_init(vpu_addr_t *vw, size_t n, float mean, float stddev)
{
	fpnum_t *x = vpu_mem_map(vw, VPU_WRONLY);
	const float limit = 2 * stddev;

	for (size_t i = 0; i < n; i++) {
		float v;

		do {
			v = normal_distribution(mean, stddev);
		} while (v > mean + limit || v < mean - limit);
		x[i] = v;
	}
	vpu_mem_unmap(vw, x);
}

/*
 * Weight initialization formulas proposed by LeCun et al, relying only
 * on the fan-in (the number of inputs) to scale the distribution.  Two
 * variants are provided, using the truncated-normal and the uniform
 * distribution respectively.
 *
 * Reference:
 *
 *	Yann LeCun, Léon Bottou, Genevieve B. Orr, Klaus-Robert Müller,
 *	(1998), "Efficient BackProp".
 *	http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf
 */
void
lecun_normal_init(vpu_addr_t *vw, const size_t n,
    const tensor_dims_t *in, const tensor_dims_t *)
{
	const size_t n_in = in->nchan * in->height * in->width;

	/*
	 * Truncating a normal distribution at +-2 standard deviations
	 * shrinks its actual (effective) standard deviation by a factor
	 * of ~0.8796; scale the input stddev up by the inverse of that
	 * factor so that the samples, once truncated, end up with the
	 * intended stddev of sqrt(1 / n_in).
	 */
	const fpnum_t stddev = sqrtf(1.0 / n_in) / 0.8796256;
	truncated_normal_rnd_init(vw, n, 0, stddev);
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
he_normal_init(vpu_addr_t *vw, const size_t n,
    const tensor_dims_t *in, const tensor_dims_t *)
{
	const size_t n_in = in->nchan * in->height * in->width;
	const fpnum_t stddev = sqrtf(2.0 / n_in);
	normal_rnd_init(vw, n, 0, stddev);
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
glorot_uniform_init(vpu_addr_t *vw, const size_t n,
    const tensor_dims_t *in, const tensor_dims_t *out)
{
	const size_t n_in = in->nchan * in->height * in->width;
	const size_t n_out = out->nchan * out->height * out->width;
	const fpnum_t m = sqrtf(6.0) / sqrtf(n_in + n_out);
	uniform_rnd_init(vw, n, -m, m);
}
