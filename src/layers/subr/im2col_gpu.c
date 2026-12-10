/*
 * Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * im2col and col2im: OpenCL implementation using CLBlast.
 * See im2col.c for comments.
 *
 * CLBlast uses the same layout of the columns as CPU implementation.
 */

#include <clblast_c.h>

#define	_IM2COL_IMPL_PRIVATE
#include "nn_impl.h"
#include "vpu_opencl_impl.h"
#include "layerops.h"
#include "vector.h"
#include "utils.h"

static void
gpu_im2col(tensor_t *im, const unsigned ksize, const unsigned stride,
    const unsigned pad, const unsigned dilation, tensor_t *col)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	const tensor_dims_t *im_dims = &im->dims;
	const vpu_addr_t vim = tensor_get_vals(im);
	vpu_addr_t vcol = tensor_get_vals(col);
	CLBlastStatusCode code;

	im2col_check_dims(im, ksize, stride, pad, dilation, col);
	vpu_addr_verify(&vim, tensor_get_nbytes(im));
	vpu_addr_verify(&vcol, tensor_get_nbytes(col));

	code = CLBlastSim2col(CLBlastKernelModeCrossCorrelation,
	    im->batch_size * im_dims->nchan, im_dims->height, im_dims->width,
	    ksize, ksize, pad, pad, stride, stride, dilation, dilation,
	    vim.obj->memobj, vim.off / sizeof(float),
	    vcol.obj->memobj, vcol.off / sizeof(float),
	    &vcl->cl_cmdq, NULL);
	if (__predict_false(code != CLBlastSuccess)) {
		app_dbgx("CLBlastSim2col() failed with code %d", code);
		vcl->cl_errcode = CL_INVALID_VALUE;
	}
}

static void
gpu_col2im(tensor_t *col, const unsigned ksize, const unsigned stride,
    const unsigned pad, const unsigned dilation, tensor_t *im)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	const tensor_dims_t *im_dims = &im->dims;
	const vpu_addr_t vcol = tensor_get_vals(col);
	vpu_addr_t vim = tensor_get_vals(im);
	CLBlastStatusCode code;

	im2col_check_dims(im, ksize, stride, pad, dilation, col);
	vpu_addr_verify(&vcol, tensor_get_nbytes(col));
	vpu_addr_verify(&vim, tensor_get_nbytes(im));

	/*
	 * CLBlast col2im adds the values to the buffer, therefore clear
	 * it first.  Note: the operations are executed in order.
	 */
	vec_init(&vim, 0, tensor_get_size(im));

	code = CLBlastScol2im(CLBlastKernelModeCrossCorrelation,
	    im->batch_size * im_dims->nchan, im_dims->height, im_dims->width,
	    ksize, ksize, pad, pad, stride, stride, dilation, dilation,
	    vcol.obj->memobj, vcol.off / sizeof(float),
	    vim.obj->memobj, vim.off / sizeof(float),
	    &vcl->cl_cmdq, NULL);
	if (__predict_false(code != CLBlastSuccess)) {
		app_dbgx("CLBlastScol2im() failed with code %d", code);
		vcl->cl_errcode = CL_INVALID_VALUE;
	}
}

static void __constructor_p(1000)
im2col_gpu_ops_register(void)
{
	static const im2col_ops_t im2col_gpu_ops = {
		.im2col		= gpu_im2col,
		.col2im		= gpu_col2im,
	};
	vpu_register_ops(VPU_GPU_OPENCL, V_IM2COL_OPS, &im2col_gpu_ops, NULL);
}
