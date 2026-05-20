#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "avif/avif.h"

#define GRID_Y 56
#define GRID_UV 28
#define OUT_CHANNELS 56
#define GRID_Y2 (GRID_Y * GRID_Y)
#define GRID_UV2 (GRID_UV * GRID_UV)
#define OUT_ELEMS (OUT_CHANNELS * GRID_Y2)

typedef struct odango_coeff_accum
{
    int count;
    int capacity;
    int * planes;
    int * xs;
    int * ys;
    int * widths;
    int * heights;
    int * tx_types;
    int * coeffs;
    int * modes;
    int * uv_modes;
    int * tx_sizes;
    int * eobs;
    int failed;
} odango_coeff_accum;

static int16_t clamp_i16(int32_t value)
{
    if (value > 32767) {
        return 32767;
    }
    if (value < -32768) {
        return -32768;
    }
    return (int16_t)value;
}

static void accum_free(odango_coeff_accum * acc)
{
    free(acc->planes);
    free(acc->xs);
    free(acc->ys);
    free(acc->widths);
    free(acc->heights);
    free(acc->tx_types);
    free(acc->coeffs);
    free(acc->modes);
    free(acc->uv_modes);
    free(acc->tx_sizes);
    free(acc->eobs);
    memset(acc, 0, sizeof(*acc));
}

static int grow_int_array(int ** ptr, int old_capacity, int new_capacity, int stride)
{
    int * next = (int *)realloc(*ptr, (size_t)new_capacity * (size_t)stride * sizeof(int));
    if (!next) {
        return -1;
    }
    if (new_capacity > old_capacity) {
        memset(next + ((size_t)old_capacity * (size_t)stride),
               0,
               (size_t)(new_capacity - old_capacity) * (size_t)stride * sizeof(int));
    }
    *ptr = next;
    return 0;
}

static int accum_reserve_one(odango_coeff_accum * acc)
{
    if (acc->count < acc->capacity) {
        return 0;
    }
    const int old_capacity = acc->capacity;
    const int new_capacity = old_capacity ? old_capacity * 2 : 1024;
    if (grow_int_array(&acc->planes, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->xs, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->ys, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->widths, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->heights, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->tx_types, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->coeffs, old_capacity, new_capacity, 16) != 0 ||
        grow_int_array(&acc->modes, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->uv_modes, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->tx_sizes, old_capacity, new_capacity, 1) != 0 ||
        grow_int_array(&acc->eobs, old_capacity, new_capacity, 1) != 0) {
        acc->failed = 1;
        return -1;
    }
    acc->capacity = new_capacity;
    return 0;
}

static void coeff_callback(void * user_data, const avifCoeffBlock * block)
{
    odango_coeff_accum * acc = (odango_coeff_accum *)user_data;
    if (!acc || !block || acc->failed) {
        return;
    }
    if (accum_reserve_one(acc) != 0) {
        return;
    }

    const int i = acc->count++;
    acc->planes[i] = block->plane;
    acc->xs[i] = block->x;
    acc->ys[i] = block->y;
    acc->widths[i] = block->width;
    acc->heights[i] = block->height;
    acc->tx_types[i] = block->txType;
    acc->modes[i] = block->mode;
    acc->uv_modes[i] = block->uv_mode;
    acc->tx_sizes[i] = block->txSize;

    const int coeff_count = (block->coeffCount < 16) ? (int)block->coeffCount : 16;
    int last_nonzero = 0;
    for (int c = 0; c < coeff_count; ++c) {
        const int value = block->coeffs ? (int)block->coeffs[c] : 0;
        acc->coeffs[i * 16 + c] = value;
        if (value != 0) {
            last_nonzero = c + 1;
        }
    }
    for (int c = coeff_count; c < 16; ++c) {
        acc->coeffs[i * 16 + c] = 0;
    }
    acc->eobs[i] = last_nonzero;
}

static int fill_grid_full(const odango_coeff_accum * acc, int16_t * out)
{
    const int uv_channels = 18;
    const int uv_elems = 2 * uv_channels * GRID_UV2;
    int16_t * uv = (int16_t *)calloc((size_t)uv_elems, sizeof(int16_t));
    if (!uv) {
        return -1;
    }

    memset(out, 0, OUT_ELEMS * sizeof(int16_t));

    for (int i = 0; i < acc->count; ++i) {
        int p = acc->planes[i];
        int bx = acc->xs[i] / 4;
        int by = acc->ys[i] / 4;
        int bw = acc->widths[i] / 4;
        int bh = acc->heights[i] / 4;
        if (bw < 1) {
            bw = 1;
        }
        if (bh < 1) {
            bh = 1;
        }
        const int * coeffs = &acc->coeffs[i * 16];

        if (p == 0) {
            if (bx >= GRID_Y || by >= GRID_Y) {
                continue;
            }
            if (bx + bw > GRID_Y) {
                bw = GRID_Y - bx;
            }
            if (by + bh > GRID_Y) {
                bh = GRID_Y - by;
            }
            for (int dy = 0; dy < bh; ++dy) {
                for (int dx = 0; dx < bw; ++dx) {
                    const int pos = (by + dy) * GRID_Y + (bx + dx);
                    for (int c = 0; c < 16; ++c) {
                        out[c * GRID_Y2 + pos] = clamp_i16(coeffs[c]);
                    }
                    out[48 * GRID_Y2 + pos] = (int16_t)acc->tx_types[i];
                    out[50 * GRID_Y2 + pos] = (int16_t)acc->tx_sizes[i];
                    out[51 * GRID_Y2 + pos] = (int16_t)acc->modes[i];
                    out[52 * GRID_Y2 + pos] = (int16_t)acc->uv_modes[i];
                    out[53 * GRID_Y2 + pos] = (int16_t)acc->eobs[i];
                }
            }
        } else {
            if (bx >= GRID_UV || by >= GRID_UV) {
                continue;
            }
            if (bx + bw > GRID_UV) {
                bw = GRID_UV - bx;
            }
            if (by + bh > GRID_UV) {
                bh = GRID_UV - by;
            }
            const int ui = p - 1;
            if (ui < 0 || ui > 1) {
                continue;
            }
            const int off = ui * uv_channels * GRID_UV2;
            for (int dy = 0; dy < bh; ++dy) {
                for (int dx = 0; dx < bw; ++dx) {
                    const int pos = (by + dy) * GRID_UV + (bx + dx);
                    for (int c = 0; c < 16; ++c) {
                        uv[off + c * GRID_UV2 + pos] = clamp_i16(coeffs[c]);
                    }
                    uv[off + 16 * GRID_UV2 + pos] = (int16_t)acc->tx_types[i];
                    uv[off + 17 * GRID_UV2 + pos] = (int16_t)acc->eobs[i];
                }
            }
        }
    }

    for (int ui = 0; ui < 2; ++ui) {
        const int off = ui * uv_channels * GRID_UV2;
        const int cbase = (ui == 0) ? 16 : 32;
        const int eob_ch = (ui == 0) ? 54 : 55;

        for (int c = 0; c < 16; ++c) {
            for (int y = 0; y < GRID_UV; ++y) {
                for (int x = 0; x < GRID_UV; ++x) {
                    const int16_t v = uv[off + c * GRID_UV2 + y * GRID_UV + x];
                    const int oy = y * 2;
                    const int ox = x * 2;
                    out[(cbase + c) * GRID_Y2 + oy * GRID_Y + ox] = v;
                    out[(cbase + c) * GRID_Y2 + oy * GRID_Y + ox + 1] = v;
                    out[(cbase + c) * GRID_Y2 + (oy + 1) * GRID_Y + ox] = v;
                    out[(cbase + c) * GRID_Y2 + (oy + 1) * GRID_Y + ox + 1] = v;
                }
            }
        }

        if (ui == 0) {
            for (int y = 0; y < GRID_UV; ++y) {
                for (int x = 0; x < GRID_UV; ++x) {
                    const int16_t v = uv[off + 16 * GRID_UV2 + y * GRID_UV + x];
                    const int oy = y * 2;
                    const int ox = x * 2;
                    out[49 * GRID_Y2 + oy * GRID_Y + ox] = v;
                    out[49 * GRID_Y2 + oy * GRID_Y + ox + 1] = v;
                    out[49 * GRID_Y2 + (oy + 1) * GRID_Y + ox] = v;
                    out[49 * GRID_Y2 + (oy + 1) * GRID_Y + ox + 1] = v;
                }
            }
        }

        for (int y = 0; y < GRID_UV; ++y) {
            for (int x = 0; x < GRID_UV; ++x) {
                const int16_t v = uv[off + 17 * GRID_UV2 + y * GRID_UV + x];
                const int oy = y * 2;
                const int ox = x * 2;
                out[eob_ch * GRID_Y2 + oy * GRID_Y + ox] = v;
                out[eob_ch * GRID_Y2 + oy * GRID_Y + ox + 1] = v;
                out[eob_ch * GRID_Y2 + (oy + 1) * GRID_Y + ox] = v;
                out[eob_ch * GRID_Y2 + (oy + 1) * GRID_Y + ox + 1] = v;
            }
        }
    }

    free(uv);
    return 0;
}

int odango_avif_decode_coeffs_into(const uint8_t * data,
                                   size_t data_size,
                                   int16_t * output,
                                   size_t output_elems)
{
    if (!data || !output || output_elems < OUT_ELEMS) {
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

    odango_coeff_accum acc;
    memset(&acc, 0, sizeof(acc));

    avifCoeffExtractConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.callback = coeff_callback;
    cfg.userData = &acc;
    cfg.coeffsOnly = AVIF_TRUE;
    cfg.outputMode = AVIF_COEFF_OUTPUT_QUANTIZED;
    avifDecoderSetCoeffExtractConfig(decoder, &cfg);

    avifResult result = avifDecoderReadMemory(decoder, image, data, data_size);
    int status = 0;
    if (result != AVIF_RESULT_OK) {
        status = (int)result;
    } else if (acc.failed) {
        status = -3;
    } else if (acc.count <= 0) {
        status = -4;
    } else if (fill_grid_full(&acc, output) != 0) {
        status = -5;
    }

    accum_free(&acc);
    avifImageDestroy(image);
    avifDecoderDestroy(decoder);
    return status;
}

int odango_avif_coeff_output_elems(void)
{
    return OUT_ELEMS;
}
