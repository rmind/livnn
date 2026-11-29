/*
* Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
* All rights reserved.
*
* Use is subject to license terms, as specified in the LICENSE file.
*/

#ifndef	_ACTIVATION_SUBR_H_
#define	_ACTIVATION_SUBR_H_

/*
 * Activation functions.
 */

typedef void (*activation_func_t)(const vpu_addr_t *,
    vpu_addr_t *, const size_t);

typedef struct {
	activation_func_t	activation_func;
	activation_func_t	grad_func;
} activation_func_map_t;

const activation_func_map_t *	activations_get_func(activation_id_t);

#endif
