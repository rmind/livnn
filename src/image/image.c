/*
 * Copyright (c) 2025 Mindaugas Rasiukevicius <rmind at noxt eu>
 * All rights reserved.
 *
 * Use is subject to license terms, as specified in the LICENSE file.
 */

/*
 * Interface to encode/decode images.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdarg.h>
#include <inttypes.h>
#include <errno.h>
#include <setjmp.h>

#include <jpeglib.h>
#include <spng.h>
#include <vips/vips.h>
#if defined(error_exit)
#undef error_exit  // XXX: leak from vips.h
#endif

#define	_IMAGE_PRIVATE
#include "tensor_impl.h"
#include "image.h"
#include "utils.h"

/*
 * image_create: create an "empty" (non-initialized) image of given size.
 */
image_t *
image_create(unsigned width, unsigned height, unsigned channels)
{
	const size_t data_len = width * height * channels;
	image_t *img;

	ASSERT(data_len > 0);

	if ((img = malloc(offsetof(image_t, data[data_len]))) == NULL) {
		return NULL;
	}
	// Zero the header; MIN() as sizeof() considers alignment.
	memset(img, 0, MIN(sizeof(image_t), data_len));
	img->width = width;
	img->height = height;
	img->channels = channels;
	return img;
}

/*
 * JPEG and PNG decoders.
 */

typedef struct {
	struct jpeg_error_mgr pub;
	jmp_buf jmpbuf;
} jpeg_decode_err_t;

static void
jpeg_decode_error_exit(j_common_ptr cinfo)
{
	jpeg_decode_err_t *err = (jpeg_decode_err_t *)cinfo->err;
	(*cinfo->err->output_message)(cinfo);
	longjmp(err->jmpbuf, 1);
}

static image_t *
image_decode_jpeg(const void *buf, size_t len)
{
	struct jpeg_decompress_struct cinfo;
	size_t nchan, off, row_stride;
	jpeg_decode_err_t jerr;
	image_t *img = NULL;

	/*
	 * Initialize the error as well as decompression objects and set
	 * the memory buffer as a source.
	 *
	 * Note: libjpeg's default error handler terminates the process on
	 * malformed input, so install a custom one.  This is frustrating.
	 */
	cinfo.err = jpeg_std_error(&jerr.pub);
	jerr.pub.error_exit = jpeg_decode_error_exit;

	if (setjmp(jerr.jmpbuf)) {
		free(img);
		jpeg_destroy_decompress(&cinfo);
		return NULL;
	}

	jpeg_create_decompress(&cinfo);
	jpeg_mem_src(&cinfo, buf, len);

	/*
	 * Read the header and begin decompressing.
	 * We request the RGB output.
	 */
	if (jpeg_read_header(&cinfo, true) != JPEG_HEADER_OK) {
		jpeg_destroy_decompress(&cinfo);
		return NULL;
	}
	cinfo.out_color_space = JCS_RGB;

	jpeg_start_decompress(&cinfo);
	nchan = cinfo.output_components;

	img = image_create(cinfo.output_width, cinfo.output_height, nchan);
	if (img == NULL) {
		goto out;
	}

	/*
	 * Scan the "lines".
	 */
	row_stride = cinfo.output_width * nchan;
	off = 0;

	while (cinfo.output_scanline < cinfo.output_height) {
		uint8_t *jbufs[] = { (uint8_t *)img->data + off };
		jpeg_read_scanlines(&cinfo, jbufs, 1);

		ASSERT(nchan * (cinfo.output_scanline - 1) * img->width == off);
		off += row_stride;
	}
	ASSERT(img->width && img->height && img->channels);
out:
	/* Release the resources. */
	jpeg_finish_decompress(&cinfo);
	jpeg_destroy_decompress(&cinfo);
	return img;
}

static image_t *
image_decode_png(const void *buf, size_t len)
{
	image_t *img = NULL;
	struct spng_ihdr ihdr;
	spng_ctx *ctx;
	size_t data_len;

	/*
	 * Create PNG parser context, set the memory buffer a source
	 * and get the size from the PNG header.
	 */
	if ((ctx = spng_ctx_new(0)) == NULL) {
		return NULL;
	}
	spng_set_png_buffer(ctx, buf, len);
	if (spng_get_ihdr(ctx, &ihdr) != 0) {
		goto out;
	}
	data_len = ihdr.width * ihdr.height * 3 /* RGB */;

	if ((img = image_create(ihdr.width, ihdr.height, 3)) == NULL) {
		goto out;
	}

	if (spng_decode_image(ctx, img->data, data_len, SPNG_FMT_RGB8, 0)) {
		free(img);
		img = NULL;
		goto out;
	}
	ASSERT(img->width && img->height && img->channels);
out:
	spng_ctx_free(ctx);
	return img;
}

/*
 * image_decode: read the buffer of a specified image type (JPEG, PNG)
 * and decode into a plain bitmap (8 bits per RGB channel).
 */
image_t *
image_decode(const void *buf, size_t len, image_type_t type)
{
	switch (type) {
	case IMAGE_JPEG:
		return image_decode_jpeg(buf, len);
	case IMAGE_PNG:
		return image_decode_png(buf, len);
	default:
		break;
	}
	return NULL;
}

void
image_release(image_t *img)
{
	free(img);
}

size_t
image_get_size(const image_t *img)
{
	return img->width * img->height * img->channels;
}

/*
 * vimg_to_img: convert vips image to native image object.
 *
 * => It is the caller's responsibility to release vimg.
 */
static image_t *
vimg_to_img(VipsImage *vimg)
{
	VipsImage *vimg_conv;
	image_t *img = NULL;
	void *buf = NULL;
	size_t data_len;

	// Ensure RGB representation.
	if (vips_image_get_interpretation(vimg) != VIPS_INTERPRETATION_sRGB) {
		if (vips_colourspace(vimg, &vimg_conv,
		    VIPS_INTERPRETATION_sRGB, NULL)) {
			goto out;
		}
		g_object_unref(vimg);
		vimg = vimg_conv;
	}
	if (vips_image_get_bands(vimg) != 3) {
		if (vips_flatten(vimg, &vimg_conv, NULL)) {
			goto out;
		}
		g_object_unref(vimg);
		vimg = vimg_conv;
	}

	// Create a new image with, possibly, a new size.
	img = image_create(vips_image_get_width(vimg),
	    vips_image_get_height(vimg), vips_image_get_bands(vimg));
	if (img == NULL) {
		goto out;
	}
	ASSERT(img->channels == 3);

	// Copy over the data.
	buf = vips_image_write_to_memory(vimg, &data_len);
	memcpy(img->data, buf, data_len);
	g_free(buf);
out:
	return img;
}

/*
 * Interface for an image transformation sequence.
 */

void
image_transform_begin(image_t *img)
{
	ASSERT(img->transforming == 0);
	img->transforming++;
	img->seen_errors = 0;
}

image_t *
image_transform_getcopy(image_t *img)
{
	VipsImage *vimg = img->temp_img;

	ASSERT(img->transforming);

	// Seen any errors?
	if (img->seen_errors) {
		return NULL;
	}
	ASSERT(vimg);

	// Convert vimg to the native image_t object.
	return vimg_to_img(vimg);
}

image_t *
image_transform_complete(image_t *img)
{
	image_t *new_img;
	VipsImage *vimg;

	// Get the new image.
	ASSERT(img->transforming == 1);
	new_img = image_transform_getcopy(img);

	// Release the intermediate image.
	if ((vimg = img->temp_img) != NULL) {
		// Release the vimg.
		img->temp_img = NULL;
		g_object_unref(vimg);
	}

	// Done with transformation.
	img->transforming = 0;
	return new_img;
}

void *
image_transform_impl_enter(image_t *img)
{
	void *new_vimg;

	img->transforming++;

	if ((new_vimg = img->temp_img) == NULL) {
		// Get a new buffer.
		return vips_image_new_from_memory(img->data,
		    image_get_size(img), img->width, img->height,
		    img->channels, VIPS_FORMAT_UCHAR);
	}

	// Consume the temporary image buffer.
	img->temp_img = NULL;
	return new_vimg;
}

image_t *
image_transform_impl_exit(image_t *img, void *new_vimgp, bool error)
{
	VipsImage *new_vimg = new_vimgp;

	ASSERT(img->transforming > 0);

	// If setting a new vimg, then release the current one (if any).
	if (new_vimg && img->temp_img) {
		VipsImage *temp_vimg = img->temp_img;
		g_object_unref(temp_vimg);
		img->temp_img = NULL;
	}

	if (--img->transforming > 0) {
		/*
		 * Transformation sequence (image_transform_begin() case).
		 * Therefore, just assign the temporary vimg.  We do this
		 * regardless of the error, as it helps to free resources.
		 */
		if (new_vimg) {
			ASSERT(img->temp_img == NULL);
			img->temp_img = new_vimg;
		}
		img->seen_errors += !!error;
		return NULL;
	}

	/*
	 * Single transformation.
	 * => On success: convert vimg to img and return.
	 * => On error: release vimg and return NULL.
	 */
	if (error) {
		if (new_vimg) {
			g_object_unref(new_vimg);
		}
		return NULL;
	}
	return vimg_to_img(new_vimg);
}

/*
 * image_get_dims, image_cmp_dims: fill or compare image dimensions with
 * tensor dimensions structure.
 */

void
image_get_dims(const image_t *img, tensor_dims_t *dims)
{
	dims->nchan = img->channels;
	dims->height = img->height;
	dims->width = img->width;
}

bool
image_cmp_dims(const image_t *img, const tensor_dims_t *dims)
{
	tensor_dims_t image_dims;
	image_get_dims(img, &image_dims);
	return tensor_eq_dims(dims, &image_dims);
}

/*
 * image_write_ppm: produce an image in the Netpbm PPM format.
 */
int
image_write_ppm(const image_t *img, const char *fmt, ...)
{
	va_list ap;
	char *path = NULL;
	FILE *fp;

	ASSERT(img);

	va_start(ap, fmt);
	vasprintf(&path, fmt, ap);
	va_end(ap);

	fp = fopen(path, "w");
	free(path);

	if (fp == NULL) {
		return -1;
	}

	/*
	 * Portable PixMap (PPM), the ASCII (P3) variant.
	 */
	fprintf(fp, "P3\n%u %u\n255\n", img->width, img->height);
	for (unsigned i = 0; i < image_get_size(img); i++) {
		if (i && (i % img->channels) == 0) {
			fputs("\n", fp);
		}
		fprintf(fp, "%3u ", img->data[i]);
	}
	fclose(fp);
	return 0;
}
