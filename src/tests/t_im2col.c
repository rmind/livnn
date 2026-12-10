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

/*
 * Batch of 2 items with 2 channels: 3x3 image, 2x2 kernel and
 * stride 1, therefore the patches overlap.  The columns of each batch
 * item are 2·2² = 8 rows of 2x2 = 4 values.
 *
 * Note: the arrays are flattened as [B·C·H][W] and [B·C·K²][H_out·W_out].
 */
static void
im2col_batch_test(void)
{
	static const fpnum_t im[12][3] = {
		{   1,   2,   3 },
		{   4,   5,   6 },
		{   7,   8,   9 },
		{  11,  12,  13 },
		{  14,  15,  16 },
		{  17,  18,  19 },
		{ 101, 102, 103 },
		{ 104, 105, 106 },
		{ 107, 108, 109 },
		{ 111, 112, 113 },
		{ 114, 115, 116 },
		{ 117, 118, 119 },
	};
	static const fpnum_t cols[16][4] = {
		{   1,   2,   4,   5 },
		{   2,   3,   5,   6 },
		{   4,   5,   7,   8 },
		{   5,   6,   8,   9 },
		{  11,  12,  14,  15 },
		{  12,  13,  15,  16 },
		{  14,  15,  17,  18 },
		{  15,  16,  18,  19 },
		{ 101, 102, 104, 105 },
		{ 102, 103, 105, 106 },
		{ 104, 105, 107, 108 },
		{ 105, 106, 108, 109 },
		{ 111, 112, 114, 115 },
		{ 112, 113, 115, 116 },
		{ 114, 115, 117, 118 },
		{ 115, 116, 118, 119 },
	};
	static const fpnum_t inv_im[12][3] = {
		{   1,   4,   3 },
		{   8,  20,  12 },
		{   7,  16,   9 },
		{  11,  24,  13 },
		{  28,  60,  32 },
		{  17,  36,  19 },
		{ 101, 204, 103 },
		{ 208, 420, 212 },
		{ 107, 216, 109 },
		{ 111, 224, 113 },
		{ 228, 460, 232 },
		{ 117, 236, 119 },
	};
	tensor_t *in = tensor_create_n(2, 2, 3, 3);
	tensor_t *out_cols = tensor_create_n(2, 2, 4, 4);
	tensor_t *out_im = tensor_create_n(2, 2, 3, 3);

	TASSERT(in && out_cols && out_im);
	tensor_copyin(in, VEC(im));

	im2col(in, 2, 1, 0, 1, out_cols);
	TASSERT(validate_tensor(out_cols, 2, 2, 4, 4,
	    VEC(cols), sizeof(cols)));

	col2im(out_cols, 2, 1, 0, 1, out_im);
	TASSERT(validate_tensor(out_im, 2, 2, 3, 3,
	    VEC(inv_im), sizeof(inv_im)));

	tensor_destroy(out_cols);
	tensor_destroy(out_im);
	tensor_destroy(in);
}

int
main(void)
{
	im2col_k2s1_test();
	im2col_k2s1p1_test();
	im2col_k2s2_test();
	im2col_k3s2_test();
	im2col_batch_test();
	puts("OK");
	return 0;
}
