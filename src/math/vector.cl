/*
 * This code is in the public domain.
 */

/*
 * OpenCL implementation of vector and other mathematical operations.
 * Please refer to the vector_cpu.c for comments.
 */

kernel void
vec_ocl_init(global float *x, const unsigned x_off, const float c)
{
	const size_t i = get_global_id(0);
	x[i + x_off] = c;
}

kernel void
vec_ocl_addc_multc(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off, const float a, const float b)
{
	const size_t i = get_global_id(0);
	y[i + y_off] = (x[i + x_off] + a) * b;
}

kernel void
vec_ocl_multc_addc(global const float *x, const unsigned x_off,
    global float *y, const unsigned y_off, const float a, const float b)
{
	const size_t i = get_global_id(0);
	y[i + y_off] = (x[i + x_off] * a) + b;
}

kernel void
vec_ocl_mult(global const float *x, const unsigned x_off,
    global const float *y, const unsigned y_off,
    global float *z, const unsigned z_off)
{
	const size_t i = get_global_id(0);
	z[i + z_off] = x[i + x_off] * y[i + y_off];
}

kernel void
vec_ocl_xmult(global float *x, const unsigned x_off,
    global const float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);
	x[i + x_off] *= y[i + y_off];
}

kernel void
vec_ocl_xadd(global float *x, const unsigned x_off,
    global const float *y, const unsigned y_off)
{
	const size_t i = get_global_id(0);
	x[i + x_off] += y[i + y_off];
}

kernel void
vec_ocl_xpow(global float *x, const unsigned x_off, const float c)
{
	const size_t i = get_global_id(0);
	x[i + x_off] = pow(x[i + x_off], c);
}

kernel void
vec_ocl_xaddc(global float *x, const unsigned x_off, float c)
{
	const size_t i = get_global_id(0);
	x[i + x_off] += c;
}

kernel void
vec_ocl_xaddc_div(global float *x, const unsigned x_off,
    global const float *y, const unsigned y_off, float c)
{
	const size_t i = get_global_id(0);
	x[i + x_off] /= (y[i + y_off] + c);
}
