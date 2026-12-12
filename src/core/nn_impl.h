/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_NN_IMPL_H_
#define	_NN_IMPL_H_

#define _TENSOR_PRIVATE
#include "nn.h"
#include "tensor_impl.h"
#include "layer.h"
#include "optimizer.h"
#include "dataset.h"

/*
 * NN internal functions and structures.
 *
 * Neural network (NN) object.
 */

int	nn_adj_batchsize(nn_t *, const tensor_t *);
int	nn_train_epochs(nn_t *, dataset_t *);
bool	nn_backprop_enabled(const nn_t *);

#if defined(_NN_PRIVATE)

typedef struct {
	dataset_t *	ds;
	unsigned	epoch;
	fpnum_t		loss;
} training_ctx_t;

struct nn {
	const nn_spec_t *	spec;

	char *			errmsg;
	nn_err_t		errcode;

	unsigned		volumes_init : 1;
	unsigned		backprop_init : 1;
	unsigned		weights_init : 1;

	unsigned		max_batch_size;  // allocation capacity
	unsigned		batch_size;  // effective batch size
	unsigned		nclasses;

	unsigned		nlayers;
	layer_graph_t		graph;

	tensor_t *		loss_grad;
	optimizer_t *		optimizer;
	training_ctx_t		training_ctx;
};

#endif

/*
 * Error messaging.
 */

void	_nn_decl_err(nn_t *, int, const char *, int,
	    const char *, nn_err_t, const char *, ...);

#define	nn_decl_errx(nn, code, msg, ...) \
    _nn_decl_err((nn), LOG_ERR, \
    __FILE__, __LINE__, __func__, (code), (msg), __VA_ARGS__)

#define	nn_decl_err(nn, code, msg, ...) \
    _nn_decl_err((nn), LOG_ERR|LOG_EMSG, \
    __FILE__, __LINE__, __func__, (code), (msg), __VA_ARGS__)

#endif
