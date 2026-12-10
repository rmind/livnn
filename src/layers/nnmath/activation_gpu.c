/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include "nn.h"
#define	_VEC_IMPL_PRIVATE
#include "vpu_opencl_impl.h"
#include "activation.h"
#include "utils.h"

static const char prog[] = {
	#embed "activation.cl" suffix(,)
	'\0'
};

static const char *kernels[] = {
	[0] = "sigmoid",
	[1] = "sigmoid_grad",
	[2] = "tanh_",
	[3] = "tanh_grad",
	[4] = "silu",
	[5] = "silu_grad",
	[6] = "relu",
	[7] = "relu_grad",
	[8] = "lrelu",
	[9] = "lrelu_grad",
	[10] = "selu",
	[11] = "selu_grad",
	NULL,
};

static vpu_op_t *activation_ops[__arraycount(kernels) - 1];

static void
gpu_sigmoid(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(activation_ops[0], "pp", n, vx, vy);
}

static void
gpu_sigmoid_grad(const vpu_addr_t *vx, vpu_addr_t *vz, size_t n)
{
	vpu_opencl_run(activation_ops[1], "pp", n, vx, vz);
}

static void
gpu_tanh_(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(activation_ops[2], "pp", n, vx, vy);
}

static void
gpu_tanh_grad(const vpu_addr_t *vx, vpu_addr_t *vz, size_t n)
{
	vpu_opencl_run(activation_ops[3], "pp", n, vx, vz);
}

static void
gpu_silu(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(activation_ops[4], "pp", n, vx, vy);
}

static void
gpu_silu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, size_t n)
{
	vpu_opencl_run(activation_ops[5], "pp", n, vx, vz);
}

static void
gpu_relu(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(activation_ops[6], "pp", n, vx, vy);
}

static void
gpu_relu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, size_t n)
{
	vpu_opencl_run(activation_ops[7], "pp", n, vx, vz);
}

static void
gpu_lrelu(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(activation_ops[8], "pp", n, vx, vy);
}

static void
gpu_lrelu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, size_t n)
{
	vpu_opencl_run(activation_ops[9], "pp", n, vx, vz);
}

static void
gpu_selu(const vpu_addr_t *vx, vpu_addr_t *vy, size_t n)
{
	vpu_opencl_run(activation_ops[10], "pp", n, vx, vy);
}

static void
gpu_selu_grad(const vpu_addr_t *vx, vpu_addr_t *vz, size_t n)
{
	vpu_opencl_run(activation_ops[11], "pp", n, vx, vz);
}

static int
activations_opencl_ops_load(vpu_t *vpu)
{
	// FIXME
	return vpu_opencl_load(vpu, prog, sizeof(prog), kernels, activation_ops);
}

static void __constructor_p(1000)
activations_gpu_ops_register(void)
{
	static const activation_func_map_t func_map[] = {
		[FUNC_SIGMOID]		= { gpu_sigmoid,gpu_sigmoid_grad},
		[FUNC_TANH]		= { gpu_tanh_,	gpu_tanh_grad	},
		[FUNC_SILU]		= { gpu_silu,	gpu_silu_grad	},
		[FUNC_RELU]		= { gpu_relu,	gpu_relu_grad	},
		[FUNC_LEAKY_RELU]	= { gpu_lrelu,	gpu_lrelu_grad	},
		[FUNC_SELU]		= { gpu_selu,	gpu_selu_grad	},
	};
	vpu_register_ops(VPU_GPU_OPENCL, V_ACTIVATIONS,
	    &func_map, activations_opencl_ops_load);
}
