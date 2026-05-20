#include <stddef.h>
#include <stdint.h>

#include "avif/avif.h"

int odango_avif_decode_rgb_into(const uint8_t * data,
                                size_t data_size,
                                uint8_t * output,
                                size_t output_size,
                                int * width,
                                int * height)
{
    if (!data || !output || !width || !height) {
        return -1;
    }

    avifDecoder * decoder = avifDecoderCreate();
    avifImage * image = avifImageCreateEmpty();
    if (!decoder || !image) {
        if (decoder) {
            avifDecoderDestroy(decoder);
        }
        if (image) {
            avifImageDestroy(image);
        }
        return -2;
    }

    avifResult result = avifDecoderReadMemory(decoder, image, data, data_size);
    if (result != AVIF_RESULT_OK) {
        avifImageDestroy(image);
        avifDecoderDestroy(decoder);
        return (int)result;
    }

    const size_t needed = (size_t)image->width * (size_t)image->height * 3u;
    if (output_size < needed) {
        avifImageDestroy(image);
        avifDecoderDestroy(decoder);
        return -3;
    }

    avifRGBImage rgb;
    avifRGBImageSetDefaults(&rgb, image);
    rgb.format = AVIF_RGB_FORMAT_RGB;
    rgb.depth = 8;
    rgb.ignoreAlpha = AVIF_TRUE;
    rgb.pixels = output;
    rgb.rowBytes = image->width * 3u;

    result = avifImageYUVToRGB(image, &rgb);
    if (result != AVIF_RESULT_OK) {
        avifImageDestroy(image);
        avifDecoderDestroy(decoder);
        return (int)result;
    }

    *width = (int)image->width;
    *height = (int)image->height;
    avifImageDestroy(image);
    avifDecoderDestroy(decoder);
    return 0;
}
