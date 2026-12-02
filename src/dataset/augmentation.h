/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_AUGMENTATION_H_
#define	_AUGMENTATION_H_

#include "image.h"

/*
 * Data augmentation operations.
 */

#define	AU_RND_SCALING			(1U << 0)
#define	AU_RND_ROTATION			(1U << 1)
#define	AU_RND_TRAN_SHEAR		(1U << 2)
#define	AU_RND_FLIP			(1U << 3)
#define	AU_RND_AFFINE			\
    (AU_RND_SCALING | AU_RND_ROTATION | AU_RND_TRAN_SHEAR | AU_RND_FLIP)

#define	AU_RND_PERSPECTIVE		(1U << 4)
#define	AU_RND_HSV			(1U << 5)
#define	AU_RND_BLUR			(1U << 6)
#define	AU_CUTOUT			(1U << 7)
#define	AU_MIXUP			(1U << 8)

/*
 * Data augmentation settings (coefficients, bounds, etc).
 */

typedef struct {
	uint64_t	operations;

	// AU_RND_AFFINE:
	bool		vertical_flip;
	float		scale_min;
	float		scale_max;
	unsigned	rot_deg;
	float		trans_p;
	float		shear_p;

	// AU_RND_HSV:
	float		hue_p;
	float		sat_p;
	float		val_p;

	// AU_RND_BLUR:
	float		blur_sigma_max;

	// AU_CUTOUT:
	float		cutout_init_scale;
	unsigned	cutout_iterations;
} dataset_augment_t;

void		dataset_augment_init(dataset_augment_t *);
image_t *	image_augment(image_t *, const dataset_augment_t *);

#endif
