/*
 * Copyright (c) 2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * OpenCL implementation of the pooling operations.
 * See layers/pool.c for comments.
 *
 * The tensors are processed as (N * C) 2D planes.  Each work-item computes
 * one output element (on the forward pass) or one element of the downstream
 * gradient (on backprop).  Therefore, each element is written exactly once
 * i.e. no atomics required.
 */

/*
 * Feed-forward.
 */

kernel void
pool_max(global const float *x, const uint x_off, global float *y,
    const uint y_off, const uint h_in, const uint w_in, const uint h_out,
    const uint w_out, const uint ksize, const uint stride, const uint pad)
{
	const uint i = get_global_id(0);  // index in the output tensor
	const uint plane = i / (h_out * w_out);
	// xp - base pointer to the plane in the input tensor X
	global const float *xp = x + x_off + (plane * h_in * w_in);
	const uint oy = (i / w_out) % h_out;
	const uint ox = i % w_out;
	float a = -FLT_MAX;


	for (uint ky = 0; ky < ksize; ky++) {
		const uint y_in = (oy * stride) + ky - pad;

		if (y_in >= h_in) {
			continue;
		}
		for (uint kx = 0; kx < ksize; kx++) {
			const uint x_in = (ox * stride) + kx - pad;
			float v;

			if (x_in >= w_in) {
				continue;
			}
			v = xp[(y_in * w_in) + x_in];
			a = (a > v) ? a : v;
		}
	}
	y[i + y_off] = a;
}

kernel void
pool_avg(global const float *x, const uint x_off, global float *y,
    const uint y_off, const uint h_in, const uint w_in, const uint h_out,
    const uint w_out, const uint ksize, const uint stride, const uint pad)
{
	const uint i = get_global_id(0);  // index in the output tensor
	const uint plane = i / (h_out * w_out);
	global const float *xp = x + x_off + (plane * h_in * w_in);
	const uint oy = (i / w_out) % h_out;
	const uint ox = i % w_out;
	float a = 0;

	for (uint ky = 0; ky < ksize; ky++) {
		const uint y_in = (oy * stride) + ky - pad;

		if (y_in >= h_in) {
			continue;
		}
		for (uint kx = 0; kx < ksize; kx++) {
			const uint x_in = (ox * stride) + kx - pad;

			if (x_in >= w_in) {
				continue;
			}
			a += xp[(y_in * w_in) + x_in];
		}
	}
	y[i + y_off] = a / (ksize * ksize);
}

/*
 * pool_window_range: compute the range [start, end) of the sliding
 * window (patch) given the input position.
 */
static void
pool_window_range(const uint i, const uint n_out, const uint ksize,
    const uint stride, const uint pad, uint *o_start, uint *o_end)
{
	const uint t = i + pad;

	*o_start = (t < ksize) ? 0 : ((t - ksize) / stride) + 1;
	*o_end = min((t / stride) + 1, n_out);
}

/*
 * pool_argmax: find the first position with the greatest value in the
 * window (oy, ox) of the input plane.
 *
 * Note: the padding is enforced to be smaller than the kernel size,
 * therefore the window always has at least one element.
 */
static uint
pool_argmax(global const float *xp, const uint h_in, const uint w_in,
    const uint ksize, const uint stride, const uint pad, const uint oy,
    const uint ox)
{
	const int y0 = (int)(oy * stride) - (int)pad;
	const int x0 = (int)(ox * stride) - (int)pad;
	const uint y_start = max(y0, 0);
	const uint x_start = max(x0, 0);
	const uint y_end = min(y0 + (int)ksize, (int)h_in);
	const uint x_end = min(x0 + (int)ksize, (int)w_in);
	uint taken_idx = (y_start * w_in) + x_start;
	float mval = xp[taken_idx];

	for (uint y_in = y_start; y_in < y_end; y_in++) {
		for (uint x_in = x_start; x_in < x_end; x_in++) {
			const uint off = (y_in * w_in) + x_in;

			if (xp[off] > mval) {
				taken_idx = off;
				mval = xp[off];
			}
		}
	}
	return taken_idx;
}

/*
 * Backpropagation.
 */

kernel void
pool_max_grad(global const float *x, const uint x_off,
    global const float *dl, const uint dl_off, global float *dx,
    const uint dx_off, const uint h_in, const uint w_in, const uint h_out,
    const uint w_out, const uint ksize, const uint stride, const uint pad)
{
	const uint i = get_global_id(0);  // index in the downstream tensor
	const uint plane = i / (h_in * w_in);
	const uint off = i % (h_in * w_in);
	const uint iy = off / w_in;
	const uint ix = off % w_in;
	// xp - base pointer to the plane in the input tensor X
	global const float *xp = x + x_off + (plane * h_in * w_in);
	// dlp - base pointer to the plane in the upstream gradient
	global const float *dlp = dl + dl_off + (plane * h_out * w_out);
	uint oy_start, oy_end, ox_start, ox_end;
	float g = 0;

	pool_window_range(iy, h_out, ksize, stride, pad, &oy_start, &oy_end);
	pool_window_range(ix, w_out, ksize, stride, pad, &ox_start, &ox_end);

	for (uint oy = oy_start; oy < oy_end; oy++) {
		for (uint ox = ox_start; ox < ox_end; ox++) {
			// Take the upstream value if this element was the max.
			if (pool_argmax(xp, h_in, w_in, ksize, stride, pad,
			    oy, ox) == off) {
				g += dlp[(oy * w_out) + ox];
			}
		}
	}
	dx[i + dx_off] = g;
}

kernel void
pool_avg_grad(global const float *dl, const uint dl_off, global float *dx,
    const uint dx_off, const uint h_in, const uint w_in, const uint h_out,
    const uint w_out, const uint ksize, const uint stride, const uint pad)
{
	const uint i = get_global_id(0);  // index in the downstream tensor
	const uint plane = i / (h_in * w_in);
	const uint off = i % (h_in * w_in);
	const uint iy = off / w_in;
	const uint ix = off % w_in;
	global const float *dlp = dl + dl_off + (plane * h_out * w_out);
	const float kvol = ksize * ksize;
	uint oy_start, oy_end, ox_start, ox_end;
	float g = 0;

	pool_window_range(iy, h_out, ksize, stride, pad, &oy_start, &oy_end);
	pool_window_range(ix, w_out, ksize, stride, pad, &ox_start, &ox_end);

	for (uint oy = oy_start; oy < oy_end; oy++) {
		for (uint ox = ox_start; ox < ox_end; ox++) {
			// Distribute across all inputs in the window.
			g += dlp[(oy * w_out) + ox] / kvol;
		}
	}
	dx[i + dx_off] = g;
}
