/*
 * Unit tests: im2col() and col2im().
 * This code is in the public domain.
 */

#include <stdio.h>

#include "nn.h"
#include "layer.h"
#include "tensor.h"
#include "weights.h"
#include "layerops.h"
#include "utils.h"
#include "helpers.h"

static const fpnum_t TEST_IM[5][5] = {
	{ 1, 1, 1, 1, 1 },
	{ 1, 4, 4, 4, 1 },
	{ 1, 2, 3, 4, 1 },
	{ 1, 2, 2, 4, 1 },
	{ 1, 1, 1, 1, 1 },
};

static void
run_im2col_test(unsigned ksize, unsigned stride, unsigned padding,
    const fpnum_t *col, size_t col_size, unsigned col_h, unsigned col_w,
    const fpnum_t *inv_im, size_t inv_im_size,
    unsigned inv_im_h, unsigned inv_im_w)
{
	tensor_t *in = create_test_tensor(1, 1, 5, 5, VEC(TEST_IM));
	// expected outputs:
	tensor_t *out_cols = tensor_create_n(1, 1, col_h, col_w);
	tensor_t *out_im = tensor_create_n(1, 1, inv_im_h, inv_im_w);

	im2col(in, ksize, stride, padding, 1, out_cols);
	TASSERT(validate_tensor(out_cols, 1, 1, col_h, col_w, col, col_size));

	col2im(out_cols, ksize, stride, padding, 1, out_im);
	TASSERT(validate_tensor(out_im, 1, 1,
	    inv_im_h, inv_im_w, inv_im, inv_im_size));

	tensor_destroy(out_cols);
	tensor_destroy(out_im);
	tensor_destroy(in);
}

static void
im2col_k2s1_test(void)
{
	static const fpnum_t cols[4][16] = {
		{ 1, 1, 1, 1, 1, 4, 4, 4, 1, 2, 3, 4, 1, 2, 2, 4, },
		{ 1, 1, 1, 1, 4, 4, 4, 1, 2, 3, 4, 1, 2, 2, 4, 1, },
		{ 1, 4, 4, 4, 1, 2, 3, 4, 1, 2, 2, 4, 1, 1, 1, 1, },
		{ 4, 4, 4, 1, 2, 3, 4, 1, 2, 2, 4, 1, 1, 1, 1, 1, },
	};
	static const fpnum_t inv_im[5][5] = {
		{ 1,  2,  2, 2,  1 },
		{ 2, 16, 16, 16, 2 },
		{ 2,  8, 12, 16, 2 },
		{ 2,  8,  8, 16, 2 },
		{ 1,  2,  2,  2, 1 },
	};

	// ksize=2, stride=1, padding=0, dilation=1
	run_im2col_test(2, 1, 0,
	    VEC(cols), sizeof(cols), 4, 16,
	    VEC(inv_im), sizeof(inv_im), 5, 5);
}

static void
im2col_k2s1p1_test(void)
{
	static const fpnum_t cols[4][36] = {
		{ 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 4, 4, 4, 1,
		  0, 1, 2, 3, 4, 1, 0, 1, 2, 2, 4, 1, 0, 1, 1, 1, 1, 1 },
		{ 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 4, 4, 4, 1, 0,
		  1, 2, 3, 4, 1, 0, 1, 2, 2, 4, 1, 0, 1, 1, 1, 1, 1, 0 },
		{ 0, 1, 1, 1, 1, 1, 0, 1, 4, 4, 4, 1, 0, 1, 2, 3, 4, 1,
		  0, 1, 2, 2, 4, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0 },
		{ 1, 1, 1, 1, 1, 0, 1, 4, 4, 4, 1, 0, 1, 2, 3, 4, 1, 0,
		  1, 2, 2, 4, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0 },
	};
	static const fpnum_t inv_im[5][5] = {
		{ 4,  4,  4,  4,  4},
		{ 4, 16, 16, 16,  4},
		{ 4,  8, 12, 16,  4},
		{ 4,  8,  8, 16,  4},
		{ 4,  4,  4,  4,  4},
	};

	// ksize=2, stride=1, padding=1, dilation=1
	run_im2col_test(2, 1, 1,
	    VEC(cols), sizeof(cols), 4, 36,
	    VEC(inv_im), sizeof(inv_im), 5, 5);
}

static void
im2col_k2s2_test(void)
{
	static const fpnum_t cols[4][4] = {
		{ 1, 1, 1, 3 },
		{ 1, 1, 2, 4 },
		{ 1, 4, 1, 2 },
		{ 4, 4, 2, 4 },
	};
	static const fpnum_t inv_im[4][4] = {
		{ 1, 1, 1, 1 },
		{ 1, 4, 4, 4 },
		{ 1, 2, 3, 4 },
		{ 1, 2, 2, 4 },
	};

	// ksize=2, stride=2, padding=0, dilation=1
	run_im2col_test(2, 2, 0,
	    VEC(cols), sizeof(cols), 4, 4,
	    VEC(inv_im), sizeof(inv_im), 4, 4);
}

static void
im2col_k3s2_test(void)
{
	static const fpnum_t cols[9][4] = {
		{ 1, 1, 1, 3 },
		{ 1, 1, 2, 4 },
		{ 1, 1, 3, 1 },
		{ 1, 4, 1, 2 },
		{ 4, 4, 2, 4 },
		{ 4, 1, 2, 1 },
		{ 1, 3, 1, 1 },
		{ 2, 4, 1, 1 },
		{ 3, 1, 1, 1 },
	};
	static const fpnum_t inv_im[5][5] = {
		{ 1, 1, 2, 1, 1 },
		{ 1, 4, 8, 4, 1 },
		{ 2, 4,12, 8, 2 },
		{ 1, 2, 4, 4, 1 },
		{ 1, 1, 2, 1, 1 },
	};

	// ksize=3, stride=2, padding=0, dilation=1
	run_im2col_test(3, 2, 0,
	    VEC(cols), sizeof(cols), 9, 4,
	    VEC(inv_im), sizeof(inv_im), 5, 5);
}

int
main(void)
{
	im2col_k2s1_test();
	im2col_k2s1p1_test();
	im2col_k2s2_test();
	im2col_k3s2_test();
	puts("OK");
	return 0;
}
