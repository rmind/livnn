/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdlib.h>
#include <time.h>
#include "utils.h"

struct timing_stats {
	uint64_t	n;
	double		mean;
	struct timespec	ts;
	bool		error;
};

timing_stats_t *
timing_stats_create(void)
{
	return calloc(1, sizeof(timing_stats_t));
}

void
timing_stats_destroy(timing_stats_t *st)
{
	free(st);
}

void
stopwatch_start(timing_stats_t *st)
{
	st->error = clock_gettime(CLOCK_MONOTONIC, &st->ts) == -1;
}

uint64_t
stopwatch_end(timing_stats_t *st)
{
	struct timespec *ts = &st->ts, end;
	uint64_t elapsed, n;
	int64_t sec, usec;

	if (st->error || clock_gettime(CLOCK_MONOTONIC, &end) == -1) {
		return UINT64_MAX;
	}

	/* Convert to milliseconds. */
	sec = end.tv_sec - ts->tv_sec;
	if ((usec = (end.tv_nsec - ts->tv_nsec) / 1000) < 0) {
		sec--, usec += (1000000000L / 1000);
	}
	elapsed = sec * 1000 + (usec / 1000);

	/*
	 * Update the moving average.
	 */
	n = ++st->n;
	st->mean = st->mean - (st->mean / n) + (elapsed / n);

	return elapsed;
}
