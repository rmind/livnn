/*
 * Unit tests: softmax and loss functions.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <string.h>

#include "nn.h"
#include "tensor.h"
#include "layer.h"
#include "layerops.h"
#include "mathsubr.h"
#include "utils.h"

#include "helpers.h"

static void
softmax_test(void)
{
	static const fpnum_t x[] = { 1, 2, 3, 4, 5 };
	static const fpnum_t e[] = {
		0.0116562, 0.0316849, 0.0861285, 0.2341216, 0.6364086,
	};
	constexpr size_t n = __arraycount(x);
	fpnum_t out[n];

	memset(out, 0, sizeof(fpnum_t) * n);
	softmax(x, n, out);
	TASSERT(fpnum_vec_nearly_eq(out, e, n));
}

static void
softmax_loss_test(void)
{
	static const fpnum_t x[] = {
		-0.9, 0.5, 0.6, 0.1,
		 0.1, 0.2, 0.3, 0.4,
	};
	static const fpnum_t probs[] = {
		0.0815982, 0.3308970, 0.3656978, 0.2218069,
		0.2138382, 0.2363277, 0.2611826, 0.2886514,
	};
	static const fpnum_t targets[] = {
		0, 0, 1, 0,
		0, 1, 0, 0,
	};
	static const fpnum_t grad[] = {
		0.0407991, 0.1654485,-0.3171511, 0.1109035,
		0.1069191,-0.3818361, 0.1305913, 0.1443257,
	};
	static const fpnum_t loss = 1.2242417;
	const layer_spec_t spec = {
		.type = "softmax-loss",
	};
	tensor_t *in = create_test_tensor(2, 1, 1, 4, x);
	run_loss_test(&spec, in, probs, targets, grad, __arraycount(x), loss);
}

int
main(void)
{
	softmax_test();
	softmax_loss_test();
	puts("OK");
	return 0;
}
