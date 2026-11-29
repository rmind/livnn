/*
 * This code is in the public domain.
 */

/*
 * Activation functions: OpenCL implementation.
 * Please refer to the activation.c for comments.
 */

#define	LEAKY_RELU_ALPHA	(0.01)
#define	SELU_ALPHA		(1.67326)
#define	SELU_LAMBDA		(1.05070)

kernel void
sigmoid(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);

	y[i + y_off] = 1.0 / (1.0 + exp(-x[i + x_off]));
}

kernel void
sigmoid_grad(global const float *x, const unsigned x_off,
    global float *z, const unsigned z_off)
{
	const size_t i = get_global_id(0);
	float x_i = x[i + x_off];
	float sigmoid_x_i = 1.0 / (1.0 + exp(-x_i));

	z[i + z_off] *= sigmoid_x_i * (1 - sigmoid_x_i);
}

kernel void
tanh_(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);
	float x_i = x[i + x_off];
	float e_x = exp(x_i);
	float e_neg_x = exp(-x_i);

	y[i + y_off] = (e_x - e_neg_x) / (e_x + e_neg_x);
}

kernel void
tanh_grad(global const float *x, const unsigned x_off,
    global float *z, const unsigned z_off)
{
	const size_t i = get_global_id(0);
	float x_i = x[i + x_off];
	float e_x = exp(x_i);
	float e_neg_x = exp(-x_i);
	float tanh_x_i = (e_x - e_neg_x) / (e_x + e_neg_x);

	z[i + z_off] *= 1.0 - pow(tanh_x_i, 2);
}

kernel void
silu(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);
	float x_i = x[i + x_off];

	y[i + y_off] = x_i * (1.0 / (1.0 + exp(-x_i)));
}

kernel void
silu_grad(global const float *x, const unsigned x_off,
    global float *z, const unsigned z_off)
{
	const size_t i = get_global_id(0);
	float x_i = x[i + x_off];
	float sigmoid_x_i = 1.0 / (1.0 + exp(-x_i));

	z[i + z_off] *= sigmoid_x_i * (1 + (x_i * (1 - sigmoid_x_i)));
}

kernel void
relu(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);

	y[i + y_off] = max(x[i + x_off], 0.0);
}

kernel void
relu_grad(global const float *x, const unsigned x_off,
    global float *z, const unsigned z_off)
{
	const size_t i = get_global_id(0);

	z[i + z_off] *= x[i + x_off] > 0;
}

kernel void
lrelu(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);
	float x_i = x[i + x_off];

	y[i + y_off] = (x_i > 0) ? x_i : (x_i * LEAKY_RELU_ALPHA);
}

kernel void
lrelu_grad(global const float *x, const unsigned x_off,
    global float *z, const unsigned z_off)
{
	const size_t i = get_global_id(0);

	z[i + z_off] *= (x[i + x_off] > 0) ? 1 : LEAKY_RELU_ALPHA;
}

kernel void
selu(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);
	const float x_i = x[i + x_off];
	const float t1 = (x_i > 0) * x_i;
	const float t2 = (x_i <= 0) * (SELU_ALPHA * exp(x_i) - SELU_ALPHA);

	y[i + y_off] = SELU_LAMBDA * (t1 + t2);
}

kernel void
selu_grad(global const float *x, const unsigned x_off,
    global float *z, const unsigned z_off)
{
	const size_t i = get_global_id(0);
	const float x_i = x[i + x_off];
	const float t1 = (x_i > 0) * SELU_LAMBDA;
	const float t2 = (x_i <= 0) * (SELU_LAMBDA * SELU_ALPHA * exp(x_i));

	z[i + z_off] *= t1 + t2;
}
