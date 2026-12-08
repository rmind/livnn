/*
 * Copyright (c) 2025-2026 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Various dataset/image related transformations.
 */

#include <stdio.h>
#include <stdint.h>

#include <vips/vips.h>

#define _IMAGE_PRIVATE
#include "tensor_impl.h"
#include "image.h"
#include "mathsubr.h"
#include "dataset.h"
#include "utils.h"

/*
 * tensor_consume_image: fill the tensor item with the image values.
 * This includes the following transformations:
 *
 * - RGB channels are stacked together as separate blocks.
 * - The pixel values [0 .. 255] are scaled to [0 .. 1] and normalized
 *   using the given per-channel mean and standard deviation:
 *
 *		x̂ = (x / 255 - μ_c) / σ_c
 *
 * => The mean and standard deviation should be of the training dataset.
 *    The same values must be used for both the training and inference.
 *
 * => If norm is NULL, then the values get normalized to [-1.0 .. 1.0],
 *    which is equivalent to the mean and standard deviation of 0.5.
 *
 * => Returns -1 if the dimensions do not match or norm is invalid.
 */
int
tensor_consume_image(tensor_t *t, unsigned item, const image_t *img,
    const image_norm_t *norm)
{
	const unsigned h = img->height, w = img->width;
	const tensor_dims_t *dims = tensor_dims(t);

	if (!image_cmp_dims(img, dims)) {
		return -1;
	}
	ASSERT(tensor_get_ivolume(t) == image_get_size(img));

	if (norm) {
		if (img->channels > __arraycount(norm->mean)) {
			return -1;
		}
		for (unsigned c = 0; c < img->channels; c++) {
			if (!(norm->std[c] > 0)) {
				return -1;
			}
		}
	}

	for (unsigned c = 0; c < img->channels; c++) {
		const float mean = norm ? norm->mean[c] : 0.5;
		const float std = norm ? norm->std[c] : 0.5;
		fpnum_t * restrict vals = tensor_map_chan(t, item, c);
		unsigned i = 0;

		for (unsigned y = 0; y < h; y++) {
			for (unsigned x = 0; x < w; x++) {
				const unsigned off =
				    ((y * img->width) * img->channels) +
				    ((x * img->channels) + c);
				const float v = (float)img->data[off] / 255;

				vals[i++] = (v - mean) / std;
			}
		}
		ASSERT(i == tensor_get_cvolume(t));
	}
	return 0;
}

/*
 * image_resize: adjust the image width/height; if aspect ratio is different,
 * then fit and pad (using the white color).
 *
 * This provides the so called "letterbox" resizing method.
 */
image_t *
image_resize(image_t *img, unsigned target_width, unsigned target_height)
{
	VipsImage *vimg, *vimg_tmp = NULL;
	const double aspect = (double)img->width / img->height;
	const double target_aspect = (double)target_width / target_height;
	unsigned left, top, e_width, e_height;
	double hscale;
	bool error = true;

	vimg = image_transform_impl_enter(img);

	/*
	 * Compare the current and target aspect ratio.
	 * Fit the image and resize (using horizontal scale).
	 */
	if (aspect > target_aspect) {
		/* Image is wider than target. */
		e_width = target_width;
		e_height = (unsigned)(target_width / aspect);
	} else {
		/* Image is potentially taller than target. */
		e_width = (unsigned)(target_height * aspect);
		e_height = target_height;
	}

	hscale = (double)e_width / img->width;
	ASSERT(hscale > 0);

	if (vips_resize(vimg, &vimg_tmp, hscale, NULL)) {
		goto out;
	}
	g_object_unref(vimg);
	vimg = vimg_tmp;

	/*
	 * Apply padding, if necessary.  Implemented by embedding
	 * the resized image into the target box.
	 */
	left = (target_width - e_width) / 2;
	top = (target_height - e_height) / 2;

	if (left || top) {
		static const double black[] = { 0, 0, 0 };
		VipsArrayDouble *bg = vips_array_double_new(black,
		    __arraycount(black));

		if (vips_embed(vimg, &vimg_tmp, left, top,
		    target_width, target_height,
		    "extend", VIPS_EXTEND_BACKGROUND,
		    "background", bg, NULL)) {
			vips_area_unref(VIPS_AREA(bg));
			goto out;
		}
		g_object_unref(vimg);
		vips_area_unref(VIPS_AREA(bg));
		vimg = vimg_tmp;
	}
	error = false;
out:
	return image_transform_impl_exit(img, vimg_tmp, error);
}

/*
 * image_rotate: rotate image by the specified number of degrees (0-360°).
 */
image_t *
image_rotate(image_t *img, int degrees)
{
	VipsImage *vimg, *vimg_tmp = NULL;
	bool error;

	vimg = image_transform_impl_enter(img);
	error = vips_rotate(vimg, &vimg_tmp, -degrees, NULL) != 0;
	return image_transform_impl_exit(img, vimg_tmp, error);
}

/*
 * image_flip: flip the image horizontally, vertically or both ways.
 */
image_t *
image_flip(image_t *img, bool horizontal, bool vertical)
{
	VipsImage *vimg, *vimg_tmp = NULL;
	bool error = true;

	vimg = image_transform_impl_enter(img);
	if (horizontal) {
		if (vips_flip(vimg, &vimg_tmp,
		    VIPS_DIRECTION_HORIZONTAL, NULL)) {
			goto out;
		}
		g_object_unref(vimg);
		vimg = vimg_tmp;
	}
	if (vertical) {
		if (vips_flip(vimg, &vimg_tmp,
		    VIPS_DIRECTION_VERTICAL, NULL)) {
			goto out;
		}
		g_object_unref(vimg);
		vimg = vimg_tmp;
	}
	error = false;
out:
	return image_transform_impl_exit(img, vimg, error);
}

/*
 * image_affine: perform an affine transformation.
 *
 *	translation - (x, y) move by this delta (in pixels)
 *	shear - (horizontal, vertical) tilting (in scale between -1.0 and 1.0)
 */
image_t *
image_affine(image_t *img, const int translation[static 2],
    const float shear[static 2])
{
	VipsImage *vimg, *vimg_tmp = NULL;
	bool error;

	vimg = image_transform_impl_enter(img);
	error = vips_affine(vimg, &vimg_tmp, 1, shear[0], shear[1], 1,
	    "odx", translation[0], "ody", translation[1], NULL) != 0;
	return image_transform_impl_exit(img, vimg_tmp, error);
}

/*
 * image_blur: Gaussian blur where intensity is specified by stddev.
 */
image_t *
image_blur(image_t *img, float sigma)
{
	VipsImage *vimg, *vimg_tmp = NULL;
	bool error;

	vimg = image_transform_impl_enter(img);
	error = vips_gaussblur(vimg, &vimg_tmp, sigma, NULL) != 0;
	return image_transform_impl_exit(img, vimg_tmp, error);
}

/*
 * image_alter_hsv: perform HSV alterations.
 *
 *	hue		[-360 .. 360]
 *	saturation	[-1.0 .. 1.0]
 *	value		[-1.0 .. 1.0]
 */
image_t *
image_alter_hsv(image_t *img, int hue, float saturation, float value)
{
	VipsImage *vimg, *vimg_tmp = NULL;
	VipsImage *vimg_out[3 * 2] = { NULL };
	VipsImage **bands = vimg_out + 3;
	bool error = true;

	vimg = image_transform_impl_enter(img);

	/*
	 * Convert to HSV colorspace and extract individual HSV bands.
	 * NOTE: in Vips, the HSV values are in the [0 .. 255] range,
	 * therefore we will re-scale.
	 */
	if (vips_colourspace(vimg, &vimg_tmp, VIPS_INTERPRETATION_HSV, NULL)) {
		goto out;
	}
	g_object_unref(vimg);
	vimg = vimg_tmp;

	if (vips_extract_band(vimg, &bands[0], 0, NULL) ||
	    vips_extract_band(vimg, &bands[1], 1, NULL) ||
	    vips_extract_band(vimg, &bands[2], 2, NULL)) {
		goto out;
	}
	g_object_unref(vimg);
	vimg = NULL;

	// Hue
	if (vips_linear1(bands[0], &vimg_out[0], 1, hue * 255 / 360, NULL)) {
		goto out;
	}

	// Saturation
	if (vips_linear1(bands[1], &vimg_out[1], 1, saturation * 255, NULL)) {
		goto out;
	}

	// Value
	if (vips_linear1(bands[2], &vimg_out[2], 1, value * 255, NULL)) {
		goto out;
	}

	/*
	 * Join all the bands together and convert to our native image.
	 */
	if (vips_bandjoin(vimg_out, &vimg, 3, NULL)) {
		goto out;
	}
	error = false;
out:
	for (unsigned i = 0; i < __arraycount(vimg_out); i++) {
		if (vimg_out[i]) {
			g_object_unref(vimg_out[i]);
		}
	}
	return image_transform_impl_exit(img, vimg, error);
}

/*
 * image_composite: place the second image onto the first one at (x, y).
 * If blend = true, then two images are blended together.
 */
image_t *
image_composite(image_t *img, const image_t *img2,
    unsigned x, unsigned y, bool blend)
{
	VipsImage *vimg, *vimg2, *vimg_tmp = NULL;
	bool error;

	vimg = image_transform_impl_enter(img);
	vimg2 = vips_image_new_from_memory(img2->data, image_get_size(img2),
	    img2->width, img2->height, img2->channels, VIPS_FORMAT_UCHAR);
	ASSERT(vimg2);

	error = vips_composite2(vimg, vimg2, &vimg_tmp,
	    blend ? VIPS_BLEND_MODE_SATURATE : VIPS_BLEND_MODE_OVER,
	    "x", x, "y", y, NULL) != 0;
	g_object_unref(vimg2);

	return image_transform_impl_exit(img, vimg_tmp, error);
}

/*
 * image_generate_random: generate an image with random pixel values.
 */
image_t *
image_generate_random(unsigned width, unsigned height)
{
	image_t *img;

	if ((img = image_create(width, height, 3)) == NULL) {
		return NULL;
	}
	for (unsigned i = 0; i < image_get_size(img); i++) {
		img->data[i] = (uint8_t)random_from_range(0, 255);
	}
	return img;
}
