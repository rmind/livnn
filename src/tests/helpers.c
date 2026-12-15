/*
 * Unit tests: helpers.
 * This code is in the public domain.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>

#include "helpers.h"

static char *		test_tmpdir;
static char *		tmpfile_list[256];
static unsigned		tmpfile_count = 0;

/*
 * Temporary directory/file helpers.
 */

static void
cleanup(void)
{
	for (unsigned i = 0; i < tmpfile_count; i++) {
		char *file = tmpfile_list[i];
		unlink(file);
		free(file);
	}
	if (test_tmpdir) {
		rmdir(test_tmpdir);
		free(test_tmpdir);
	}
	tmpfile_count = 0;
	test_tmpdir = NULL;
}

char *
get_tmpdir(void)
{
	if (!test_tmpdir) {
		char tpl[256];
		strncpy(tpl, "/tmp/t_nn.XXXXXX", sizeof(tpl));
		tpl[sizeof(tpl) - 1] = '\0';
		test_tmpdir = strdup(mkdtemp(tpl));
	}
	atexit(cleanup);
	return test_tmpdir;
}

char *
get_tmpfile(const char *name)
{
	char *path;
	int ret;

	TASSERT(tmpfile_count < __arraycount(tmpfile_list));
	ret = asprintf(&path, "%s/%s", get_tmpdir(), name);
	TASSERT(ret > 0 && path != NULL);
	tmpfile_list[tmpfile_count++] = path;
	return path;
}

/*
 * NN helpers.
 */

static void *
dummy_layer_create(nn_t *, const layer_spec_t *)
{
	return malloc(1);
}

void
register_dummy_layer(void)
{
	static bool dummy_layer_registered = false;
	static const layer_ops_t ops = {
		.type = "dummy",
		.create = dummy_layer_create,
	};
	if (dummy_layer_registered) {
		return;
	}
	layer_ops_register(&ops);
	dummy_layer_registered = true;
}

layer_t *
get_dummy_layer(nn_t *nn)
{
	layer_spec_t spec = { .type = "dummy" };
	return layer_create(nn, &spec, 0, 0, 0, 0);
}

nn_t *
get_dummy_nn(void)
{
	static const layer_spec_t ls[] = {
		{ .type = "dummy" },
	};
	static const nn_spec_t test_spec = {
		.layers = ls,
		.nlayers = __arraycount(ls),
	};
	register_dummy_layer();
	return nn_create(&test_spec);
}

/*
 * Tensor helpers.
 */

tensor_t *
create_test_tensor(unsigned b, unsigned c, unsigned h, unsigned w,
    const fpnum_t *v)
{
	tensor_t *t = tensor_create_n(b, c, h, w);

	TASSERT(t != NULL);
	tensor_copyin(t, v);

	return t;
}

bool
validate_vec_eq(vpu_addr_t *vx, const fpnum_t *y, size_t n)
{
	bool eq;

	fpnum_t *x = vpu_mem_map(vx, VPU_RDONLY);
	eq = fpnum_vec_nearly_eq(x, y, n);
	vpu_mem_unmap(vx, x);

	if (!eq) {
		vec_print("result ", vx, n);
	}
	return eq;
}

static bool
basic_validate_tensor(tensor_t *t, const fpnum_t *expected_vals, size_t nbytes)
{
	fpnum_t *v;

	TASSERT(t);

	// Check the size
	if (tensor_get_nbytes(t) != nbytes) {
		tensor_print("result", t);
		return false;
	}

	// Validate the tensor values.
	v = tensor_map_vals(t);
	if (!fpnum_vec_nearly_eq(v, expected_vals, tensor_get_size(t))) {
		tensor_print("result", t);
		return false;
	}
	tensor_map_release(t);
	return true;
}

bool
validate_tensor(tensor_t *t, unsigned b, unsigned c, unsigned h,
    unsigned w, const fpnum_t *expected_vals, size_t e_nbytes)
{
	TASSERT(t);
	TASSERT(expected_vals);

	// Guard to double check the tests themselves.
	TASSERT(e_nbytes == (b * c * h * w) * sizeof(fpnum_t));

	// Validate the tensor dimensions
	TASSERT(t->batch_size == b);
	TASSERT(t->dims.nchan == c);
	TASSERT(t->dims.height == h);
	TASSERT(t->dims.width == w);

	return basic_validate_tensor(t, expected_vals, e_nbytes);
}

/*
 * Weight helpers.
 */

bool
validate_weights(const weights_t *w, weights_id_t id,
    const fpnum_t *expected_vals, size_t e_nbytes)
{
	weights_param_t param = weights_get(w, id);
	const size_t n = e_nbytes / sizeof(fpnum_t);

	if (param.size != n) {
		fprintf(stderr, "weights param %d: size %zu, expected %zu\n",
		    id, param.size, n);
		return false;
	}
	return validate_vec_eq(&param.values, expected_vals, n);
}

weights_t *
create_weights_aux(const fpnum_t *weights, size_t w_nbytes,
    const fpnum_t *bias, size_t b_nbytes, const fpnum_t *aux, size_t a_nbytes)
{
	const weights_spec_t ws = {
		.sizes = {
			[W_PARAM_WEIGHTS] = w_nbytes / sizeof(fpnum_t),
			[W_PARAM_BIAS] = b_nbytes / sizeof(fpnum_t),
			[W_PARAM_AUX] = a_nbytes / sizeof(fpnum_t),
		},
	};
	weights_t *w;
	vpu_addr_t wref;

	w = weights_create(0, &ws);
	TASSERT(w != NULL);

	wref = weights_get_values(w, W_PARAM_WEIGHTS);
	vpu_mem_copyin(weights, &wref, w_nbytes);
	if (bias) {
		vpu_addr_t bref = weights_get_values(w, W_PARAM_BIAS);
		vpu_mem_copyin(bias, &bref, b_nbytes);
	}
	if (aux) {
		vpu_addr_t aref = weights_get_values(w, W_PARAM_AUX);
		vpu_mem_copyin(aux, &aref, a_nbytes);
	}
	return w;
}

weights_t *
create_weights(const fpnum_t *weights, size_t w_nbytes,
    const fpnum_t *bias, size_t b_nbytes)
{
	return create_weights_aux(weights, w_nbytes, bias, b_nbytes, NULL, 0);
}

void
init_test_weights(weights_t *wp)
{
	static const fpnum_t W[] = {
		0.1, 0.2, 0.3, 0.4, 0.5, 0.6
	};

	static const fpnum_t B[] = {
		1.0, 2.0,
	};

	weights_param_t w = weights_get(wp, W_PARAM_0);
	weights_param_t b = weights_get(wp, W_PARAM_1);

	TASSERT(__arraycount(W) == w.size);
	TASSERT(__arraycount(B) == b.size);

	vpu_mem_copyin(W, &w.values, w.size * sizeof(fpnum_t));
	vpu_mem_copyin(B, &b.values, b.size * sizeof(fpnum_t));
}

/*
 * Layer helpers
 */

void
run_layer_test(const layer_spec_t *spec, tensor_t *in, weights_t *weights,
    const fpnum_t *e, unsigned e_nbytes, unsigned b, unsigned c, unsigned h,
    unsigned w)
{
	nn_t *nn;
	layer_t *l;
	tensor_dims_t out_dims = { 0 };
	tensor_t *out;
	int ret;

	nn = get_dummy_nn();
	l = layer_create(nn, spec, 0, 0, 0, 0);
	ret = l->ops->init(l->ctx, in->batch_size, &in->dims, &out_dims);
	TASSERT(ret == 0);

	out = tensor_create(in->batch_size, &out_dims);
	ret = l->ops->forw_prop(l->ctx, NULL, in, out, weights);
	TASSERT(ret == 0);

	ret = vpu_sync();
	TASSERT(ret == 0);

	TASSERT(validate_tensor(out, b, c, h, w, e, e_nbytes));
	if (weights) {
		weights_destroy(weights);
	}
	tensor_destroy(out);
	tensor_destroy(in);

	layer_destroy(l);
	nn_destroy(nn);
}

void
run_layer_backprop_test(const layer_spec_t *spec, tensor_t *in,
    weights_t *weights, tensor_t *loss, const fpnum_t *x_grad,
    size_t x_grad_nbytes, ...)
{
	nn_t *nn;
	layer_t *l;
	tensor_dims_t out_dims = { 0 };
	tensor_t *out, *out_grad;
	layer_iter_t *iter;
	vpu_addr_t vals;
	void *expected_vals;
	unsigned count;
	va_list ap;
	int ret;

	nn = get_dummy_nn();
	nn->backprop_init = true;  // indicate var caching

	l = layer_create(nn, spec, 0, 0, 0, 0);
	ret = l->ops->init(l->ctx, in->batch_size, &in->dims, &out_dims);
	TASSERT(ret == 0);

	ret = l->ops->init_back_prop ? l->ops->init_back_prop(l->ctx,
	    in->batch_size, &in->dims, &out_dims) : 0;
	TASSERT(ret == 0);

	/* Feed-forward. */
	out = tensor_create(in->batch_size, &out_dims);
	ret = l->ops->forw_prop(l->ctx, NULL, in, out, weights);
	TASSERT(ret == 0);

	ret = vpu_sync();
	TASSERT(ret == 0);

	if (l->ops->flags & LI_SAVE_X_REF) {
		tensor_incref(in);
		l->input_x_ref = in;
	}

	if (weights) {
		weights_spec_t ws = l->ops->calc_params(l->ctx, &in->dims);
		unsigned wflags = (l->ops->flags & LI_GRADS_ACCBUF)
		    ? W_ACCUM_BUF : 0;
		l->local_grads = weights_create(wflags, &ws);
		l->weights = weights;
	}

	iter = layer_iter_mock(l);
	TASSERT(iter);

	/*
	 * Run backpropagation; get the gradients.  The downstream gradient
	 * buffer is reused across the iterations, therefore fill it with
	 * garbage: the layer must overwrite it.
	 */
	out_grad = tensor_create(in->batch_size, &in->dims);
	vals = tensor_get_vals(out_grad);
	vec_init(&vals, 1234, tensor_get_size(out_grad));
	ret = l->ops->back_prop(l->ctx, iter, loss, out_grad, l->local_grads);
	TASSERT(ret == 0);

	ret = vpu_sync();
	TASSERT(ret == 0);

	/* Validate the downstream gradient. */
	TASSERT(basic_validate_tensor(out_grad, x_grad, x_grad_nbytes));

	/*
	 * Validate any other local gradients.
	 */
	count = 0;
	va_start(ap, x_grad_nbytes);
	while ((expected_vals = va_arg(ap, void *)) != NULL) {
		const size_t esize = va_arg(ap, size_t) / sizeof(fpnum_t);
		// If inspecting W_PARAM_AUX, then look into l->weights.
		weights_param_t grad = (count == 2)
		    ? weights_get(weights, count)
		    : weights_get(l->local_grads, count);

		TASSERT(expected_vals && esize);
		TASSERT(grad.size == esize);

		if (!validate_vec_eq(&grad.values, expected_vals, esize)) {
			vec_print("gradient: ", &grad.values, grad.size);
			abort();
		}
		count++;
	}
	va_end(ap);
	TASSERT(!l->local_grads || count);

	if (weights) {
		weights_destroy(l->local_grads);
		weights_destroy(weights);
	}
	tensor_destroy(out);
	tensor_destroy(in);

	tensor_destroy(out_grad);
	tensor_destroy(loss);

	layer_iter_destroy(iter);
	layer_destroy(l);
	nn_destroy(nn);
}

void
run_loss_test(const layer_spec_t *spec, tensor_t *in,
    const fpnum_t *e, const fpnum_t *targets, const fpnum_t *e_grad,
    const unsigned len, const fpnum_t e_loss)
{
	const size_t nbytes = len * sizeof(fpnum_t);
	nn_t *nn;
	layer_t *l;
	tensor_dims_t out_dims = { 0 };
	tensor_t *out, *grad;
	fpnum_t loss;
	int ret;

	nn = get_dummy_nn();

	l = layer_create(nn, spec, 0, 0, 0, 0);
	ret = l->ops->init(l->ctx, in->batch_size, &in->dims, &out_dims);
	TASSERT(ret == 0);

	out = tensor_create(in->batch_size, &out_dims);
	ret = l->ops->forw_prop(l->ctx, NULL, in, out, NULL);
	TASSERT(ret == 0);
	TASSERT(!e || basic_validate_tensor(out, e, nbytes));

	ret = vpu_sync();
	TASSERT(ret == 0);

	if (l->ops->flags & LI_SAVE_X_REF) {
		tensor_incref(in);
		l->input_x_ref = in;
	}

	TASSERT(l->ops->compute_loss);
	grad = tensor_create(in->batch_size, &in->dims);
	loss = l->ops->compute_loss(l->ctx, l, out, targets, grad);
	TASSERT(basic_validate_tensor(grad, e_grad, nbytes));
	TASSERT(fpnum_nearly_eq(loss, e_loss));

	tensor_destroy(grad);
	tensor_destroy(out);
	tensor_destroy(in);

	layer_destroy(l);
	nn_destroy(nn);
}

/*
 * Dataset helpers.
 */

dataset_t *
get_test_dataset(unsigned batch_size, const tensor_dims_t *dims,
    const fpnum_t *v, size_t nitems, const fpnum_t *tvec, size_t target_count)
{
	dataset_t *ds;
	tensor_t *t;
	int ret;

	t = tensor_create(nitems, dims);
	tensor_copyin(t, v);

	ds = dataset_create(batch_size, dims, target_count);
	TASSERT(ds);

	for (unsigned i = 0; i < nitems; i++) {
		const fpnum_t *v_item = tensor_map_item(t, i);
		const size_t len = tensor_get_ivolume(t) * sizeof(fpnum_t);
		const targets_val_t tv = {
			.repr = DS_TARGETS_VEC,
			.vec = (const fpnum_t *)tvec + (i * target_count),
		};
		ret = dataset_add_item(ds, v_item, len, &tv);
		TASSERT(ret == 0);
	}
	ret = dataset_complete(ds, 0);
	TASSERT(ret == 0);
	tensor_destroy(t);
	return ds;
}

nn_t *
train_test_nn(const nn_spec_t *spec, dataset_t *ds)
{
	nn_t *nn;
	int ret;

	nn = nn_create(spec);
	TASSERT(nn);

	ret = nn_init(nn, true);
	TASSERT(ret == 0);

	ret = nn_train_epochs(nn, ds);
	TASSERT(ret == 0);

	return nn;
}

nn_t *
backprop_test_nn(const nn_spec_t *spec, tensor_t *in,
    tensor_t *loss_grad, unsigned l_index)
{
	nn_t *nn;
	layer_t *l;
	int ret;

	nn = nn_create(spec);
	TASSERT(nn);

	ret = nn_init(nn, true);
	TASSERT(ret == 0);

	l = nn_lookup_layer(nn, 0);
	ret = nn_feed_forward(nn, l, in);
	TASSERT(ret == 0);

	l = nn_lookup_layer(nn, l_index);
	ret = nn_backprop(nn, l, loss_grad);
	TASSERT(ret == 0);

	return nn;
}
