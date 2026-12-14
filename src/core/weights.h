/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_LIVNN_WEIGHTS_H_
#define	_LIVNN_WEIGHTS_H_

#include <inttypes.h>
#include <stdbool.h>

#include "tensor.h"
#include "vpu.h"

struct weights;
typedef struct weights weights_t;

/*
 * Parameter identifier.
 */
typedef enum {
	W_PARAM_0 = 0,
	W_PARAM_1 = 1,
	W_PARAM_2 = 2,

	// Must be last:
	W_PARAM_COUNT,
} weights_id_t;

#define	W_PARAM_WEIGHTS	W_PARAM_0
#define	W_PARAM_BIAS	W_PARAM_1
#define	W_PARAM_AUX	W_PARAM_2	// any auxiliary state

// General flags:
#define	W_ACCUM_BUF	(1U << 0)	// allocate accumulator buffers

// Parameter flags:
#define	WP_NO_UPDATE	(1U << 0)	// do not update (non-learnable)

/*
 * Convenience wrapper for the parameter values and size.
 * Note: size is in elements rather than bytes.
 */
typedef struct {
	vpu_addr_t	values;
	size_t		size;
	uint8_t		flags;
} weights_param_t;

typedef struct {
	size_t		sizes[W_PARAM_COUNT];
	uint8_t		flags[W_PARAM_COUNT];

	/*
	 * Fan-in: the number of inputs feeding a single output unit.
	 * Fan-out: the number of outputs a single input unit feeds.
	 *
	 * Used by the common weight initialization methods.
	 */
	size_t		fan_in;
	size_t		fan_out;
} weights_spec_t;

weights_t *	weights_create(unsigned, const weights_spec_t *);
void		weights_destroy(weights_t *);

size_t		weights_total_size(const weights_t *);

void		weights_zero(weights_t *);
weights_param_t	weights_get(const weights_t *, weights_id_t);
vpu_addr_t	weights_get_values(weights_t *, weights_id_t);
vpu_addr_t	weights_get_accbuf(weights_t *, weights_id_t);

int		weights_copyout(weights_t *, fpnum_t *, size_t);
fpnum_t *	weights_map_values(weights_t *, weights_id_t);

void *		weights_param_getstate(weights_t *, weights_id_t);
void		weights_param_setstate(weights_t *, weights_id_t, void *);

tensor_t *	weights_to_tensor(weights_t *, const weights_id_t);

bool		weights_is_eq_spec(const weights_t *, const weights_t *);
void		weights_print(const char *, const weights_t *);

#endif
