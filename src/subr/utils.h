/*
 * Copyright (c) 2020-2022 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_UTILS_H_
#define	_UTILS_H_

#include <stdio.h>
#include <stdbool.h>
#include <inttypes.h>
#include <syslog.h>
#include <limits.h>
#include <assert.h>

/*
 * A regular assert (debug/diagnostic only).
 */

#if defined(DEBUG)
#define	ASSERT			assert
#else
#define	ASSERT(e)
#endif

/*
 * Branch prediction macros.
 */

#ifndef __predict_true
#define	__predict_true(x)	__builtin_expect((x) != 0, 1)
#define	__predict_false(x)	__builtin_expect((x) != 0, 0)
#endif

/*
 * Various C helpers and attribute macros.
 */

#ifndef __packed
#define	__packed		__attribute__((__packed__))
#endif

#ifndef __aligned
#define	__aligned(x)		__attribute__((__aligned__(x)))
#endif

#ifndef __unused
#define	__unused		__attribute__((__unused__))
#endif

#ifndef __arraycount
#define	__arraycount(__x)	(sizeof(__x) / sizeof(__x[0]))
#endif

#ifndef __UNCONST
#define	__UNCONST(a)		((void *)(unsigned long)(const void *)(a))
#endif

#define	__align32		__attribute__((aligned(__alignof__(uint32_t))))
#define	__align64		__attribute__((aligned(__alignof__(uint64_t))))

#ifndef ALIGNED_POINTER
#define	ALIGNED_POINTER(p,t)	((((uintptr_t)(p)) & (sizeof(t) - 1)) == 0)
#endif

/*
 * Minimum, maximum and rounding macros.
 */

#ifndef MIN
#define	MIN(x, y)	((x) < (y) ? (x) : (y))
#endif

#ifndef MAX
#define	MAX(x, y)	((x) > (y) ? (x) : (y))
#endif

#ifndef roundup2
#define	roundup2(x,m)	((((x) - 1) | ((m) - 1)) + 1)
#endif

#ifndef	SWAP
#define SWAP(a, b)	({ typeof (a) _a = (a); (a) = (b); (b) = (_a); })
#endif

/*
 * Byte-order conversions.
 */

#if __has_include (<endian.h>)
#include <endian.h>
#endif

#if __has_include (<sys/endian.h>)
#include <sys/endian.h>
#endif

#if defined(__APPLE__)
#include <libkern/OSByteOrder.h>
#include <arpa/inet.h>
#ifndef be16toh
#define	be16toh(x)	ntohs(x)
#endif
#ifndef htobe16
#define	htobe16(x)	htons(x)
#endif
#ifndef be32toh
#define	be32toh(x)	ntohl(x)
#endif
#ifndef htobe32
#define	htobe32(x)	htonl(x)
#endif
#ifndef be64toh
#define	be64toh(x)	OSSwapBigToHostInt64(x)
#endif
#ifndef htobe64
#define	htobe64(x)	OSSwapHostToBigInt64(x)
#endif
#endif

/*
 * C11 thread_local keyword.
 */

#if defined __has_include
#if __has_include (<threads.h>)
#include <threads.h>
#endif
#endif

#ifndef thread_local
#define	thread_local	_Thread_local
#endif

/*
 * Function attributes
 */

#ifndef __hot_func
#define	__hot_func		__attribute__((hot))
#endif

#ifndef __always_inline
#define	__always_inline		__attribute__((__always_inline__))
#endif

#ifndef __noinline
#define	__noinline		__attribute__((__noinline__))
#endif

#ifndef __constructor
#define	__constructor		__attribute__((constructor))
#endif

#ifndef __constructor_p
#define	__constructor_p(p)	__attribute__((constructor(p)))
#endif

#ifndef __destructor
#define	__destructor		__attribute__((destructor))
#endif

/*
 * DSO visibility.
 */

#ifndef __dso_public
#define	__dso_public	__attribute__((__visibility__("default")))
#else
#define	__dso_public
#endif

/*
 * Log interface.
 */

extern int app_log_level;

int	app_set_loglevel(const char *);

void	_app_log(int, const char *, int, const char *, const char *, ...);

#define	LOG_EMSG	(1U << 31)

/* Optimize-out the debug logging. */
#ifdef DEBUG
#define	app_dbgx(m, ...)	if (__predict_false(app_log_level >= LOG_DEBUG)) \
    _app_log(LOG_DEBUG, __FILE__, __LINE__, __func__, m, __VA_ARGS__)
#define	app_dbg(m, ...)		if (__predict_false(app_log_level >= LOG_DEBUG)) \
    _app_log(LOG_DEBUG|LOG_EMSG, __FILE__, __LINE__, __func__, m, __VA_ARGS__)
#else
#define	app_dbgx(m, ...)
#define	app_dbg(m, ...)
#endif

/*
 * Misc.
 */

ssize_t	fs_write(int, const void *, size_t);
ssize_t	fs_read(int, void *, size_t);
void *	fs_read_file(const char *, size_t *);

struct timing_stats;
typedef struct timing_stats timing_stats_t;

timing_stats_t *timing_stats_create(void);
void		timing_stats_destroy(timing_stats_t *);
void		stopwatch_start(timing_stats_t *);
uint64_t	stopwatch_end(timing_stats_t *);

#endif
