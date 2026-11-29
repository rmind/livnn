/*
 * Copyright (c) 2022, 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef _DEQUE_H_
#define _DEQUE_H_

#include <stdbool.h>

typedef struct deque deque_t;

deque_t *	deque_create(unsigned);
void		deque_destroy(deque_t *);

int		deque_push(deque_t *, void *);
void *		deque_pop_front(deque_t *);
void *		deque_pop_back(deque_t *);

void **		deque_get_array(deque_t *);
void *		deque_get(deque_t *, unsigned);
void		deque_set(deque_t *, unsigned, void *);
void *		deque_peek_last(deque_t *);
size_t		deque_count(const deque_t *);

int		deque_check_error(deque_t *, bool);

#endif
