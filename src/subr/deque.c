/*
 * Copyright (c) 2022-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Double-ended queue (deque) using a circular array.
 */

#include <stdlib.h>
#include <errno.h>

#include "deque.h"
#include "utils.h"

struct deque {
	unsigned	start;		// offset to the first element
	unsigned	count;		// the number of elements
	unsigned	capacity;	// the capacity of the deque
	bool		error;		// if error occurred during push
	void **		elements;
};

#define	DEQUE_STEP	(32)

deque_t *
deque_create(unsigned capacity)
{
	deque_t *dq;

	if ((dq = calloc(1, sizeof(deque_t))) == NULL) {
		return NULL;
	}
	dq->capacity = capacity ? capacity : DEQUE_STEP;
	dq->elements = calloc(dq->capacity, sizeof(void *));
	if (!dq->elements) {
		free(dq);
		return NULL;
	}
	return dq;
}

void
deque_destroy(deque_t *dq)
{
	free(dq->elements);
	free(dq);
}

void *
deque_pop_front(deque_t *dq)
{
	void *elm;

	if (!dq->count) {
		return NULL;
	}

	elm = dq->elements[dq->start];
	dq->elements[dq->start] = NULL;

	if (++dq->start == dq->capacity) {
		dq->start = 0;
	}
	dq->count--;
	return elm;
}

void *
deque_pop_back(deque_t *dq)
{
	unsigned last;
	void *elm;

	if (!dq->count) {
		return NULL;
	}
	last = dq->start + --dq->count;
	if (last >= dq->capacity) {
		last -= dq->capacity;
	}
	elm = dq->elements[last];
	dq->elements[last] = NULL;
	return elm;
}

int
deque_push(deque_t *dq, void *elm)
{
	unsigned next;

	/*
	 * If the queue is full, then extend it.
	 */
	if (dq->count == dq->capacity) {
		void **elements, *it_elm;
		unsigned i, add, count = dq->count;

		/*
		 * Grow by 10% rounded to a minimum step.
		 */
		add = roundup2((unsigned)(dq->capacity * 0.1 + 1), DEQUE_STEP);
		elements = calloc(dq->capacity + add, sizeof(void *));
		if (!elements) {
			dq->error = true;
			return -1;
		}

		/*
		 * Copy over all elements.
		 */
		i = 0;
		while ((it_elm = deque_pop_front(dq)) != NULL) {
			elements[i++] = it_elm;
		}
		free(dq->elements);
		dq->elements = elements;

		/* Starting over. */
		dq->start = 0;
		dq->count = count;
		dq->capacity += add;
	}

	next = dq->start + dq->count;
	if (next >= dq->capacity) {
		next -= dq->capacity;
	}
	dq->elements[next] = elm;
	dq->count++;

	return 0;
}

static inline unsigned
index_to_slot(const deque_t *dq, const unsigned i)
{
	unsigned slot = dq->start + i;

	ASSERT(i < dq->count);

	if (slot >= dq->capacity) {
		slot -= dq->capacity;
	}
	return slot;
}

void *
deque_get(deque_t *dq, unsigned i)
{
	const unsigned slot = index_to_slot(dq, i);
	return dq->elements[slot];
}

void
deque_set(deque_t *dq, unsigned i, void *val)
{
	const unsigned slot = index_to_slot(dq, i);
	dq->elements[slot] = val;
}

void *
deque_peek_last(deque_t *dq)
{
	return dq->count ? dq->elements[dq->start + dq->count - 1] : NULL;
}

size_t
deque_count(const deque_t *dq)
{
	return dq->count;
}

int
deque_check_error(deque_t *dq, bool clear)
{
	if (__predict_false(dq->error)) {
		if (clear) {
			dq->error = false;
		}
		return ENOMEM;
	}
	return 0;
}
