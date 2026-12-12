#ifndef FRAME_ESTIMATION_H
#define FRAME_ESTIMATION_H

#include <stdint.h>

#define BLOCK_SIZE 16

typedef struct {
    int16_t  dx;    /* horizontal motion vector  */
    int16_t  dy;    /* vertical motion vector    */
    uint32_t sad;   /* best SAD score            */
} MotionResult;

static inline int block_cols(int width)  { return width / BLOCK_SIZE; }
static inline int block_rows(int height) { return height / BLOCK_SIZE; }
static inline int total_blocks(int width, int height) {
    return block_cols(width) * block_rows(height);
}

/*
 * Process block linear indices [start, end).
 *
 * For each block, exhaustively searches a (2R+1) x (2R+1) window of
 * candidate offsets (dx, dy) around the block's own position in the
 * previous frame.  Candidates whose 16x16 window would extend outside
 * the previous frame are skipped.  On equal SAD, the first candidate
 * encountered in dy-outer / dx-inner order wins.
 *
 * prev, curr     : row-major grayscale frames, width*height bytes each
 * width, height  : frame dimensions in pixels
 * search_radius  : R (e.g. 8 or 16)
 * start, end     : linear block-index range [start, end), row-major
 * results        : output array of end-start elements, indexed by idx - start
 */
void estimate_blocks(const uint8_t *prev, const uint8_t *curr,
                     int width, int height, int search_radius,
                     int start, int end,
                     MotionResult *results);

/*
 * Load a binary PGM (P5, 8-bit) file.  Returns a malloc'd buffer of
 * width*height bytes.  Sets *out_width and *out_height on success.
 * Returns NULL on error.
 */
uint8_t *load_pgm(const char *path, int *out_width, int *out_height);

#endif /* FRAME_ESTIMATION_H */