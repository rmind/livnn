/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Vector and other mathematical operations.
 *
 * Uses CLBlast and a few manual OpenCL implementations.
 * Please refer to the vector_cpu.c for comments.
 *
 * References:
 *
 *	Cedric Nugteren, (2017), "CLBlast: A Tuned OpenCL BLAS Library".
 *	https://arxiv.org/pdf/1705.05249v2
 */

#include <clblast_c.h>

#define	_VEC_IMPL_PRIVATE
#include "vpu_opencl_impl.h"
#include "matrix.h"
#include "vector.h"
#include "utils.h"

static const char prog[] = {
	#embed "vector.cl" suffix(,)
	'\0'
};

static const char *kernels[] = {
	[0] = "vec_ocl_init",
	[1] = "vec_ocl_mult",
	[2] = "vec_ocl_xmult",
	[3] = "vec_ocl_xadd",
	[4] = "vec_ocl_xpow",
	[5] = "vec_ocl_xaddc",
	[6] = "vec_ocl_xaddc_div",
	[7] = "vec_ocl_multc_addc",
	[8] = "vec_ocl_addc_multc",
	NULL,
};

static vpu_op_t *vec_ops[__arraycount(kernels) - 1];

static void
vec_ocl_init(vpu_addr_t *vx, const fpnum_t c, size_t off, size_t len)
{
#ifdef __APPLE__
	vpu_addr_t vxo = vpu_mem_addr_at(vx, off);
	vpu_opencl_run(vec_ops[0], "pf", len, &vxo, c);
#else
	vpu_opencl_t *vcl = vpu_get_opencl();
	vpu_mem_t *xobj = vx->obj;

	vcl->cl_errcode = clEnqueueFillBuffer(vcl->cl_cmdq, xobj->memobj,
	    &c, sizeof(c), vx->off + (off * sizeof(c)), len * sizeof(c),
	    0, NULL, NULL);
#endif
}

static void
vec_ocl_copy(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	const vpu_mem_t *xobj = vx->obj;
	vpu_mem_t *yobj = vy->obj;

	vpu_addr_verify(vx, n * sizeof(float));
	vpu_addr_verify(vy, n * sizeof(float));

	vcl->cl_errcode = clEnqueueCopyBuffer(vcl->cl_cmdq, xobj->memobj,
	    yobj->memobj, vx->off, vy->off, n * sizeof(float), 0, NULL, NULL);
}

static int
vec_ocl_matmul(const matrix_t *a, const matrix_t *b,
    matrix_t *c, unsigned flags)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	unsigned a_rows = a->rows, a_columns = a->columns;
	unsigned b_rows = b->rows, b_columns = b->columns;
	const vpu_addr_t *va = &a->values, *vb = &b->values;
	vpu_addr_t *vc = &c->values;
	CLBlastStatusCode code;

	if (flags & MATRIX_A_T) {
		SWAP(a_rows, a_columns);
	}
	if (flags & MATRIX_B_T) {
		SWAP(b_rows, b_columns);
	}
	if (a_columns != b_rows) {
		return -1;
	}
	if (c->rows != a_rows || c->columns != b_columns) {
		return -1;
	}

	code = CLBlastSgemm(
	    CLBlastLayoutRowMajor,
	    (flags & MATRIX_A_T) ? CLBlastTransposeYes : CLBlastTransposeNo,
	    (flags & MATRIX_B_T) ? CLBlastTransposeYes : CLBlastTransposeNo,
	    a_rows, b_columns, a_columns,
	    1.0,
	    va->obj->memobj, va->off / sizeof(float), a->columns,
	    vb->obj->memobj, vb->off / sizeof(float), b->columns,
	    0.0,
	    vc->obj->memobj, vc->off / sizeof(float), c->columns,
	    &vcl->cl_cmdq, NULL
	);
	if (__predict_false(code != CLBlastSuccess)) {
		app_dbgx("CLBlastSgemm() failed with code %d", code);
		vcl->cl_errcode = CL_INVALID_VALUE;
		return -1;
	}
	return 0;
}

static void
vec_ocl_sum(const vpu_addr_t *vx, size_t n, vpu_addr_t *vr)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	vpu_mem_t *xobj = vx->obj;
	vpu_mem_t *robj = vr->obj;
	CLBlastStatusCode code;

	vpu_addr_verify(vx, n * sizeof(float));
	vpu_addr_verify(vr, 1 * sizeof(float));

	code = CLBlastSsum(n, robj->memobj, vr->off / sizeof(float),
	    xobj->memobj, vx->off / sizeof(float), 1, &vcl->cl_cmdq, NULL);
	if (__predict_false(code != CLBlastSuccess)) {
		app_dbgx("CLBlastSsum() failed with code %d", code);
		vcl->cl_errcode = CL_INVALID_VALUE;
	}
}

#if 0
static fpnum_t
vec_ocl_max(const vpu_addr_t *vx, size_t n, vpu_addr_t *vr)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	vpu_mem_t *xobj = vx->obj;
	vpu_mem_t *robj = vr->obj;

	vpu_addr_verify(vx, n * sizeof(float));
	vpu_addr_verify(vr, 1 * sizeof(float));

	vcl->cl_errcode = CLBlastiSmax(n, vr->memobj, vr->off,
	    xobj->memobj, vx->off / sizeof(float), 1, &vcl->cl_cmdq, NULL);
}
#endif

static void
vec_ocl_mult(const vpu_addr_t *vx, const vpu_addr_t *vy,
    vpu_addr_t *vz, size_t n)
{
	vpu_opencl_run(vec_ops[1], "ppp", n, vx, vy, vz);
}

static void
vec_ocl_xmult(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(vec_ops[2], "pp", n, vx, vy);
}

static void
vec_ocl_xadd(vpu_addr_t *vx, const vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(vec_ops[3], "pp", n, vx, vy);
}

static void
vec_ocl_xpow(vpu_addr_t *vx, size_t n, const fpnum_t c)
{
	vpu_opencl_run(vec_ops[4], "pf", n, vx, c);
}

static void
vec_ocl_xaddc(vpu_addr_t *vx, size_t n, fpnum_t c)
{
	vpu_opencl_run(vec_ops[5], "pf", n, vx, c);
}

static void
vec_ocl_xmultc(vpu_addr_t *vx, size_t n, fpnum_t c)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	const float alpha = c;

	vpu_addr_verify(vx, n * sizeof(float));

	vcl->cl_errcode = CLBlastSscal(n, alpha, vx->obj->memobj,
	    vx->off / sizeof(float), 1, &vcl->cl_cmdq, NULL);
}

static void
vec_ocl_xmult_addc(vpu_addr_t *vx, const vpu_addr_t *vy,
    size_t n, fpnum_t c)
{
	vpu_opencl_t *vcl = vpu_get_opencl();
	const float alpha = c;

	vpu_addr_verify(vx, n * sizeof(float));
	vpu_addr_verify(vy, n * sizeof(float));

	vcl->cl_errcode = CLBlastSaxpy(n, alpha,
	    vy->obj->memobj, vy->off / sizeof(float), 1,
	    vx->obj->memobj, vx->off / sizeof(float), 1,
	    &vcl->cl_cmdq, NULL);
}

static void
vec_ocl_xaddc_div(vpu_addr_t *vx, const vpu_addr_t *vy,
    size_t n, fpnum_t c)
{
	vpu_opencl_run(vec_ops[6], "ppf", n, vx, vy, c);
}

static void
vec_ocl_multc_addc(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n,
    fpnum_t a, fpnum_t b)
{
	vpu_opencl_run(vec_ops[7], "ppff", n, vx, vy, a, b);
}

static void
vec_ocl_addc_multc(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n,
    fpnum_t a, fpnum_t b)
{
	vpu_opencl_run(vec_ops[8], "ppff", n, vx, vy, a, b);
}

static int
vec_ocl_ops_load(vpu_t *vpu)
{
	// FIXME
	return vpu_opencl_load(vpu, prog, sizeof(prog), kernels, vec_ops);
}

static void __constructor_p(1000)
vec_ocl_ops_register(void)
{
	static const vec_ops_t vec_ocl_ops = {
		.init		= vec_ocl_init,
		.copy		= vec_ocl_copy,
		.matmul		= vec_ocl_matmul,
		.sum		= vec_ocl_sum,
		.addc_multc	= vec_ocl_addc_multc,
		.multc_addc	= vec_ocl_multc_addc,
		.mult		= vec_ocl_mult,
		.xmult		= vec_ocl_xmult,
		.xadd		= vec_ocl_xadd,
		.xpow		= vec_ocl_xpow,
		.xaddc		= vec_ocl_xaddc,
		.xmultc		= vec_ocl_xmultc,
		.xmult_addc	= vec_ocl_xmult_addc,
		.xaddc_div	= vec_ocl_xaddc_div,
	};
	vpu_register_ops(VPU_GPU_OPENCL, V_VECTOR_OPS, &vec_ocl_ops, vec_ocl_ops_load);
}
