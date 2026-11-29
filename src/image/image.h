/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

#ifndef	_IMAGE_H_
#define	_IMAGE_H_

struct image;
typedef struct image image_t;

typedef enum {
	IMAGE_NONE = 0,
	IMAGE_JPEG,
	IMAGE_PNG,
} image_type_t;

#if defined(_IMAGE_PRIVATE)

struct image {
	unsigned	width;
	unsigned	height;
	unsigned	channels;

	// Intermediate image for in-place transformations.
	unsigned	transforming;
	unsigned	seen_errors;
	void *		temp_img;

	/*
	 * Layout.
	 *
	 * Each pixel is represented as N channels (normally,
	 * three RGB bytes) in sequence, therefore:
	 *
	 *	[ R_0, G_0, B_0, R_1, G_1, B_1, R_2, ... ]
	 */
	uint8_t		data[];
};

void *		image_transform_impl_enter(image_t *);
image_t *	image_transform_impl_exit(image_t *, void *, bool);

#endif

/*
 * Image API.
 */

image_t *	image_create(unsigned, unsigned, unsigned);
image_t	*	image_decode(const void *, size_t, image_type_t);
void		image_release(image_t *);

size_t		image_get_size(const image_t *);
void		image_get_dims(const image_t *, tensor_dims_t *);
bool		image_cmp_dims(const image_t *, const tensor_dims_t *);

int		image_write_ppm(const image_t *, const char *, ...);

/*
 * An API to perform a sequence of transformations.  Typical usage:
 *
 *	image_transform_begin(img);
 *	(void)image_resize(img, 32, 32);
 *	(void)image_blur(img, 1);
 *	new_img = image_transform_complete(img);
 *	image_release(img);
 *
 *	// use new_img (on error, it will be NULL)
 */

void		image_transform_begin(image_t *);
image_t *	image_transform_getcopy(image_t *);
image_t *	image_transform_complete(image_t *);

/*
 * Image transformations.
 */
image_t *	image_resize(image_t *, unsigned, unsigned);
image_t *	image_rotate(image_t *, int);
image_t *	image_affine(image_t *, const int [static 2],
		    const float [static 2]);
image_t *	image_flip(image_t *, bool, bool);
image_t *	image_blur(image_t *, float);
image_t *	image_alter_hsv(image_t *, int, float, float);
image_t *	image_composite(image_t *, const image_t *,
		    unsigned, unsigned, bool);
image_t *	image_generate_random(unsigned, unsigned);

#endif
