#include "frame_estimation.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/*  Core block-matching kernel                                         */
/* ------------------------------------------------------------------ */

void estimate_blocks(const uint8_t *prev, const uint8_t *curr,
                     int width, int height, int search_radius,
                     int start, int end,
                     MotionResult *results)
{
    const int bc = block_cols(width);
    const int R  = search_radius;

    for (int idx = start; idx < end; idx++) {
        const int by    = idx / bc;
        const int bx    = idx % bc;
        const int cur_x = bx * BLOCK_SIZE;
        const int cur_y = by * BLOCK_SIZE;

        int16_t  best_dx  = 0;
        int16_t  best_dy  = 0;
        uint32_t best_sad = UINT32_MAX;

        /* dy-outer, dx-inner: deterministic tie-breaking */
        for (int dy = -R; dy <= R; dy++) {
            for (int dx = -R; dx <= R; dx++) {
                const int prev_x = cur_x + dx;
                const int prev_y = cur_y + dy;

                /* Skip candidates whose 16x16 window would extend outside the frame */
                if (prev_x < 0 || prev_y < 0 ||
                    prev_x + BLOCK_SIZE > width ||
                    prev_y + BLOCK_SIZE > height)
                    continue;

                uint32_t sad = 0;
                for (int py = 0; py < BLOCK_SIZE; py++) {
                    const uint8_t *prev_row =
                        prev + (size_t)(prev_y + py) * width + prev_x;
                    const uint8_t *curr_row =
                        curr + (size_t)(cur_y + py) * width + cur_x;
                    for (int px = 0; px < BLOCK_SIZE; px++) {
                        sad += (uint32_t)(prev_row[px] > curr_row[px]
                                          ? prev_row[px] - curr_row[px]
                                          : curr_row[px] - prev_row[px]);
                    }
                }

                /* Strict less-than: first minimum in iteration order wins */
                if (sad < best_sad) {
                    best_sad = sad;
                    best_dx  = (int16_t)dx;
                    best_dy  = (int16_t)dy;
                }
            }
        }

        /* Correct indexing: convert global index to local offset */
        int local_idx = idx - start;
        results[local_idx].dx  = best_dx;
        results[local_idx].dy  = best_dy;
        results[local_idx].sad = best_sad;
    }
}

/* ------------------------------------------------------------------ */
/*  PGM (P5, 8-bit) loader                                            */
/* ------------------------------------------------------------------ */

/* Skip whitespace and '#' comments; return 1 if a non-ws char is
 * buffered back, 0 on EOF. */
static int pgm_skip_ws(FILE *f)
{
    int c;
    while ((c = fgetc(f)) != EOF) {
        if (c == '#') {
            while ((c = fgetc(f)) != '\n' && c != EOF)
                ;
        } else if (c > ' ') {
            ungetc(c, f);
            return 1;
        }
    }
    return 0;
}

static int pgm_read_int(FILE *f)
{
    if (!pgm_skip_ws(f))
        return -1;
    int val;
    if (fscanf(f, "%d", &val) != 1)
        return -1;
    return val;
}

uint8_t *load_pgm(const char *path, int *out_width, int *out_height)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Error: cannot open '%s'\n", path);
        return NULL;
    }

    /* Magic number */
    int c1 = fgetc(f), c2 = fgetc(f);
    if (c1 != 'P' || c2 != '5') {
        fprintf(stderr, "Error: '%s' is not a binary PGM (P5)\n", path);
        fclose(f);
        return NULL;
    }

    int w = pgm_read_int(f);
    int h = pgm_read_int(f);
    int maxval = pgm_read_int(f);
    if (w <= 0 || h <= 0 || maxval <= 0) {
        fprintf(stderr, "Error: bad PGM dimensions in '%s'\n", path);
        fclose(f);
        return NULL;
    }
    if (maxval > 255) {
        fprintf(stderr, "Error: '%s' has maxval %d (need 8-bit)\n",
                path, maxval);
        fclose(f);
        return NULL;
    }

    /* Exactly one whitespace byte between maxval and pixel data */
    fgetc(f);

    /* Check for integer overflow before allocation */
    if ((size_t)w > SIZE_MAX / (size_t)h) {
        fprintf(stderr, "Error: image dimensions too large in '%s'\n", path);
        fclose(f);
        return NULL;
    }
    size_t n = (size_t)w * (size_t)h;
    uint8_t *data = malloc(n);
    if (!data) {
        fprintf(stderr, "Error: malloc failed for %dx%d\n", w, h);
        fclose(f);
        return NULL;
    }
    if (fread(data, 1, n, f) != n) {
        fprintf(stderr, "Error: short read on '%s'\n", path);
        free(data);
        fclose(f);
        return NULL;
    }

    fclose(f);
    *out_width  = w;
    *out_height = h;
    return data;
}

