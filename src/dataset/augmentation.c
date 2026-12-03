/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Data augmentation.
 *
 * It is a technique used to generate more data samples from the existing
 * dataset, thus increasing its size, diversity and variation.  Typically,
 * it involves semi-randomized transformations.  Data augmentation is one
 * of the *regularization* techniques in neural networks.
 *
 * Reference:
 *
 *	Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton, (2012),
 *	"ImageNet Classification with Deep Convolutional Neural Networks".
 *	https://dl.acm.org/doi/10.1145/3065386
 */

#include <stdlib.h>
#include <inttypes.h>
#include <errno.h>

#define	_IMAGE_PRIVATE
#include "tensor.h"
#include "augmentation.h"
#include "mathsubr.h"
#include "image.h"
#include "utils.h"

/*
 * dataset_augment_init: set the default values.
 */
void
dataset_augment_init(dataset_augment_t *spec)
{
	if (spec->operations & AU_RND_SCALING) {
		/*
		 * Random scaling between 0.8 and 1.2.
		 */
		spec->scale_min = spec->scale_min ?: 0.8;
		spec->scale_max = spec->scale_max ?: 1.2;
	}
	if (spec->operations & AU_RND_ROTATION) {
		/*
		 * Random angle between 0° and 360°.
		 */
		spec->rot_deg = spec->rot_deg ?: 360;
	}
	if (spec->operations & AU_RND_TRAN_SHEAR) {
		/*
		 * Translation: random move by up to ±10% of width/height.
		 * Shearing: random shearing with angle ±20°.
		 */
		spec->trans_p = spec->trans_p ?: 0.10;
		spec->shear_p = spec->shear_p ?: 0.20;
	}
	if (spec->operations & AU_RND_HSV) {
		/*
		 * HSV augmentation.  Random gain of up to ±50%.
		 */
		spec->hue_p = spec->hue_p ?: 0.50;
		spec->sat_p = spec->sat_p ?: 0.50;
		spec->val_p = spec->val_p ?: 0.50;
	}
	if (spec->operations & AU_RND_BLUR) {
		/*
		 * Gaussian blur: up to two standard deviations.
		 */
		spec->blur_sigma_max = spec->blur_sigma_max ?: 2;
	}
	if (spec->operations & AU_CUTOUT) {
		spec->cutout_init_scale = spec->cutout_init_scale ?: 0.5;
		spec->cutout_iterations = spec->cutout_iterations ?: 5;
	}
}

#if defined(DISABLE_IMAGE)

image_t *
image_augment(image_t *, const dataset_augment_t *)
{
	errno = ENOTSUP;
	return NULL;
}

#else

static image_t *
image_augment_cutout(image_t *img, const dataset_augment_t *spec)
{
	/*
	 * CutOut/random erasing: randomly masks image regions.
	 * Reference:
	 *
	 *	Zhun Zhong et al, (2020),
	 *	"Random Erasing Data Augmentation".
	 *	https://arxiv.org/pdf/1708.04896
	 */

	float s = spec->cutout_init_scale;
	unsigned nmasks = 1;

	for (unsigned i = 0; i < spec->cutout_iterations; i++) {
		for (unsigned c = 0; c < nmasks; c++) {
			unsigned w = random_from_range(1, img->width) * s;
			unsigned h = random_from_range(1, img->height) * s;
			unsigned x, y;
			image_t *mask;

			w = MAX(w, 1);
			h = MAX(h, 1);

			x = random_from_range(0, img->width - w);
			y = random_from_range(0, img->height - h);

			if ((mask = image_generate_random(w, h)) != NULL) {
				image_composite(img, mask, x, y, false);
				image_release(mask);
			}
		}

		/*
		 * Geometric progression: if the initial scale is up to 50%,
		 * then it will have 1 mask; in the next iteration, it will
		 * be 25% and 2 masks; then 12.5% and 4 masks; and so on.
		 */
		s /= 2;
		nmasks *= 2;
	}
	return img;
}

image_t *
image_augment(image_t *img, const dataset_augment_t *spec)
{
	/*
	 * Begin transformations: an intermediate image structure will
	 * be used and all transformations will be applied on it until
	 * the image_finish_transform().
	 */
	image_transform_begin(img);

	if (spec->operations & AU_CUTOUT) {
		image_augment_cutout(img, spec);
	}

	if (spec->operations & AU_MIXUP) {
		/*
		 * MixUp: combine pairs of images and their labels,
		 * e.g. blend two images, thus improving generalization.
		 * Reference:
		 *
		 *	Hongyi Zhang et al, (2017),
		 *	"mixup: Beyond Empirical Risk Minimization".
		 *	https://arxiv.org/pdf/1710.09412
		 *
		 * TODO
		 */
	}

	if (spec->operations & AU_RND_HSV) {
		const int hue = random_from_range(-360, 360) * spec->hue_p;
		const float sat = random_from_range(-1.0, 1.0) * spec->sat_p;
		const float val = random_from_range(-1.0, 1.0) * spec->val_p;
		image_alter_hsv(img, hue, sat, val);
	}

	if (spec->operations & AU_RND_BLUR) {
		/*
		 * Random Gaussian blur.
		 */
		const float sigma = random_from_range(0, spec->blur_sigma_max);
		image_blur(img, sigma);
	}

	if (spec->operations & AU_RND_PERSPECTIVE) {
		/*
		 * Random perspective transformation (warp).
		 *
		 * TODO
		 */
	}

	if (spec->operations & AU_RND_FLIP) {
		/*
		 * Random horizontal and, if enabled, vertical flipping.
		 */
		const uint8_t flip = (uint8_t)random();
		const bool hflip = !(flip & 0x1), vflip = !(flip & 0x2);
		image_flip(img, hflip, spec->vertical_flip ? vflip: false);
	}

	if (spec->operations & AU_RND_TRAN_SHEAR) {
		/*
		 * Affine transformations: translation and shearing.
		 */
		const float p = spec->trans_p;
		const int translation[2] = {
			random_from_range(-img->width, img->width) * p,
			random_from_range(-img->height, img->height) * p,
		};
		const float shear[2] = {
			random_from_range(-1.0, 1.0) * spec->shear_p,
			random_from_range(-1.0, 1.0) * spec->shear_p,
		};
		image_affine(img, translation, shear);
	}

	if (spec->operations & AU_RND_ROTATION) {
		const unsigned degrees = random() % (spec->rot_deg + 1);
		image_rotate(img, degrees);
	}

	if (spec->operations & AU_RND_SCALING) {
		/*
		 * Random scaling i.e. resizing and cropping.
		 * Note: use normal distribution here.
		 */
#if 0
		const float scale = normal_distribution_from_range(
			spec->scale_min, spec->scale_min
		);
		image_scale_crop(img, scale);
#else
		abort();
#endif
	}

	/*
	 * Finish the transformations: produce the image_t representation.
	 *
	 * If any of the above transformations encountered an error, this
	 * function will free intermediate resources and will return NULL.
	 */
	return image_transform_complete(img);
}

#endif
