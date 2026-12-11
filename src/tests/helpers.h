/*
 * Unit tests: helpers.
 * This code is in the public domain.
 */

#ifndef	_HELPERS_H_
#define	_HELPERS_H_

#include <err.h>

#define _NN_PRIVATE
#include "nn_impl.h"
#include "tensor_impl.h"
#include "layer.h"
#include "dataset.h"
#include "mathsubr.h"
#include "vector.h"
#include "utils.h"

#define	TASSERT(e)	{ if (!(e)) { \
    fprintf(stderr, "assert failed at %s:%d\n", __FILE__, __LINE__); abort(); } }

#define	VEC(mv)		((const fpnum_t *)(mv))

char *		get_tmpdir(void);
char *		get_tmpfile(const char *);

nn_t *		get_dummy_nn(void);
void		register_dummy_layer(void);
layer_t *	get_dummy_layer(nn_t *);

bool		validate_vec_eq(vpu_addr_t *, const fpnum_t *, size_t);
bool		validate_tensor(tensor_t *, unsigned, unsigned, unsigned,
		    unsigned, const fpnum_t *, size_t);
bool		validate_weights(const weights_t *, weights_id_t,
		    const fpnum_t *, size_t);

tensor_t *	create_test_tensor(unsigned, unsigned, unsigned, unsigned,
		    const fpnum_t *);
weights_t *	create_weights_aux(const fpnum_t *, size_t,
		    const fpnum_t *, size_t, const fpnum_t *, size_t);
weights_t *	create_weights(const fpnum_t *, size_t,
		    const fpnum_t *, size_t);
void		init_test_weights(weights_t *);

void		run_layer_test(const layer_spec_t *, tensor_t *, weights_t *,
		    const fpnum_t *, unsigned, unsigned, unsigned, unsigned,
		    unsigned);
void		run_layer_backprop_test(const layer_spec_t *, tensor_t *,
		    weights_t *, tensor_t *, const fpnum_t *, size_t, ...);

void		run_loss_test(const layer_spec_t *, tensor_t *,
		    const fpnum_t *, const fpnum_t *, const fpnum_t *,
		    const unsigned, const fpnum_t);

dataset_t *	get_test_dataset(unsigned, const tensor_dims_t *,
		    const fpnum_t *, size_t, const fpnum_t *, const size_t);

nn_t *		train_test_nn(const nn_spec_t *, dataset_t *);
nn_t *		backprop_test_nn(const nn_spec_t *,
		    tensor_t *, tensor_t *, unsigned);

#endif
