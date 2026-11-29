/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#include <stdbool.h>
#include <stdlib.h>
#include <math.h>

#include "mathsubr.h"
#include "utils.h"

/*
 * norm_pixel_val: normalize and center the pixel value.
 *
 * => Converts [0 .. 255] to [-1.0 .. 1.0] range.
 */
float
norm_pixel_val(unsigned val)
{
	/*
	 * Normalize into range.  The general formula:
	 *
	 * old_range = val_max - val_min
	 * new_range = new_val_max - new_val_min
	 * new_val = new_val_min + new_range * ((val - val_min) / old_range)
	 */
	return -1 + 2 * ((float)val / (256 - 1));
}

/*
 * random_from_range: generate a random number from a given range.
 */
float
random_from_range(float min, float max)
{
	const float range = (max - min);
	const float div = (float)RAND_MAX / range;
	return min + (rand() / div);
}

/*
 * normal_distribution: Marsaglia polar method to generate numbers
 * from the Gaussian distribution.
 *
 * Reference:
 *
 *	Mike Giles, lecture on "Numerical Methods II",
 *	Oxford University Mathematical Institute.
 *	https://people.maths.ox.ac.uk/gilesm/mc/mc/lec1.pdf
 */
float
normal_distribution(float mean, float stddev)
{
	static thread_local bool use_spare = false;
	static thread_local float spare;
	float y1, y2, rs, x;

	if (use_spare) {
		use_spare = false;
		return stddev * spare + mean;
	}
	use_spare = true;

	do {
		y1 = random_from_range(-1.0, 1.0);
		y2 = random_from_range(-1.0, 1.0);
		rs = (y1 * y1) + (y2 * y2);
	} while (rs >= 1.0 || rs == 0.0);

	x = sqrt(-2.0 * log(rs) / rs);
	spare = x * y2;

	return stddev * (x * y1) + mean;
}

/*
 * normal_distribution_from_range: generate numbers from the normal
 * distribution within the given range.
 *
 * WARNING: Likely neither the fastest nor the most accurate method,
 * but the historigram looks decent and should be good enough for now.
 */
float
normal_distribution_from_range(float minval, float maxval)
{
	const float mean = (minval + maxval) / 2;
	const float stddev = (maxval - minval) / 6;
	float v;

	do {
		v = normal_distribution(mean, stddev);
	} while (v > maxval || v < minval);

	return v;
}
