/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_OPTIMIZER_H_
#define	_OPTIMIZER_H_

/*
 * Optimizer.
 */

typedef struct optimizer optimizer_t;

optimizer_t *optimizer_create(const optim_spec_t *);
void	optimizer_destroy(optimizer_t *);

int	optimizer_wstate_init(optimizer_t *, weights_t *);
void	optimizer_wstate_destroy(const optimizer_t *, weights_t *);

size_t	optimizer_wstate_nbytes(const optimizer_t *, weights_t *);
void *	optimizer_wstate_export(const optimizer_t *, weights_t *);
void	optimizer_wstate_import(const optimizer_t *, weights_t *, const void *);

void	optimizer_update(const optimizer_t *, const weights_t *, weights_t *);

#if defined(_OPTIM_PRIVATE)

typedef struct {
	void *	(*param_state_create)(optimizer_t *, const weights_param_t *);
	void	(*param_state_destroy)(const optimizer_t *, void *);
	size_t	(*param_state_size)(const optimizer_t *, void *);
	void	(*param_state_export)(const optimizer_t *, void *, void *);
	void	(*param_state_import)(const optimizer_t *, void *, const void *);
	void	(*update)(void *, const vpu_addr_t *, vpu_addr_t *, size_t);
} optimizer_ops_t;

typedef struct optimizer {
	optimizer_id_t		algo;
	const optimizer_ops_t *	ops;
	optim_spec_t		spec;
	tensor_t *		tmpbuf;
} optimizer_t;

int	optimizer_ensure_tempbuf(optimizer_t *, unsigned, size_t);

/*
 * Optimizer initializers.
 */
void	sgd_optimizer_init(optimizer_t *);
void	adamw_optimizer_init(optimizer_t *);

#endif

#endif
