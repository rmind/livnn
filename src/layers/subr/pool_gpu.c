/*
 * Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Pooling operations: OpenCL implementation.
 * See layers/pool.c and pool.cl for comments.
 */

#define	_POOL_IMPL_PRIVATE
#include "nn_impl.h"
#include "vpu_opencl_impl.h"
#include "layerops.h"
#include "utils.h"

static const char prog[] = {
	#embed "pool.cl" suffix(,)
	'\0'
};

static const char *kernels[] = {
	[0] = "pool_max",
	[1] = "pool_avg",
	[2] = "pool_max_grad",
	[3] = "pool_avg_grad",
	NULL,
};

static vpu_op_t *pool_ops[__arraycount(kernels) - 1];

/*
 * The dimensions and pooling parameters passed to all kernels.
 */
#define	POOL_DIMS(idims, odims, layer)				\
    (uint32_t)(idims)->height, (uint32_t)(idims)->width,	\
    (uint32_t)(odims)->height, (uint32_t)(odims)->width,	\
    (uint32_t)(layer)->kernel_size, (uint32_t)(layer)->stride,	\
    (uint32_t)(layer)->padding

static void
ocl_pool_forward(const vpu_op_t *op, const pool_layer_t *layer,
    tensor_t *in, tensor_t *out)
{
	const vpu_addr_t vx = tensor_get_vals(in);
	vpu_addr_t vy = tensor_get_vals(out);

	// The input may be smaller than the output (with padding).
	vpu_addr_verify(&vx, tensor_get_nbytes(in));

	vpu_opencl_run(op, "Ppuuuuuuu", tensor_get_size(out), &vx, &vy,
	    POOL_DIMS(&in->dims, &out->dims, layer));
}

static void
ocl_maxpool_forward(const pool_layer_t *layer, tensor_t *in, tensor_t *out)
{
	ocl_pool_forward(pool_ops[0], layer, in, out);
}

static void
ocl_avgpool_forward(const pool_layer_t *layer, tensor_t *in, tensor_t *out)
{
	ocl_pool_forward(pool_ops[1], layer, in, out);
}

static void
ocl_maxpool_backward(const pool_layer_t *layer, tensor_t *x,
    tensor_t *upstream_grad, tensor_t *downstream_grad)
{
	const tensor_dims_t *idims = &downstream_grad->dims;
	const tensor_dims_t *odims = &upstream_grad->dims;
	const vpu_addr_t vx = tensor_get_vals(x);
	const vpu_addr_t vdl = tensor_get_vals(upstream_grad);
	vpu_addr_t vdx = tensor_get_vals(downstream_grad);

	ASSERT(tensor_eq_dims(&x->dims, idims));
	vpu_addr_verify(&vdl, tensor_get_nbytes(upstream_grad));

	vpu_opencl_run(pool_ops[2], "pPpuuuuuuu",
	    tensor_get_size(downstream_grad), &vx, &vdl, &vdx,
	    POOL_DIMS(idims, odims, layer));
}

static void
ocl_avgpool_backward(const pool_layer_t *layer,
    tensor_t *upstream_grad, tensor_t *downstream_grad)
{
	const tensor_dims_t *idims = &downstream_grad->dims;
	const tensor_dims_t *odims = &upstream_grad->dims;
	const vpu_addr_t vdl = tensor_get_vals(upstream_grad);
	vpu_addr_t vdx = tensor_get_vals(downstream_grad);

	vpu_addr_verify(&vdl, tensor_get_nbytes(upstream_grad));

	vpu_opencl_run(pool_ops[3], "Ppuuuuuuu",
	    tensor_get_size(downstream_grad), &vdl, &vdx,
	    POOL_DIMS(idims, odims, layer));
}

static int
pool_opencl_ops_load(vpu_t *vpu)
{
	return vpu_opencl_load(vpu, prog, sizeof(prog), kernels, pool_ops);
}

static void __constructor_p(1000)
pool_ocl_ops_register(void)
{
	static const pool_ops_t pool_ocl_ops = {
		.maxpool_forward	= ocl_maxpool_forward,
		.maxpool_backward	= ocl_maxpool_backward,
		.avgpool_forward	= ocl_avgpool_forward,
		.avgpool_backward	= ocl_avgpool_backward,
	};
	vpu_register_ops(VPU_GPU_OPENCL, V_POOL_OPS, &pool_ocl_ops,
	    pool_opencl_ops_load);
}
