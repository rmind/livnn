/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_MATHSUBR_H_
#define	_MATHSUBR_H_

#include <stdbool.h>
#include "tensor.h"

float		norm_pixel_val(unsigned);

float		random_from_range(float, float);

float		normal_distribution(float, float);
float		normal_distribution_from_range(float, float);

bool		fpnum_nearly_eq(const fpnum_t, const fpnum_t);
bool		fpnum_vec_nearly_eq(const fpnum_t *, const fpnum_t *, size_t);

void		fpnum_print(const char *, const fpnum_t *, size_t);

#endif
