#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <omp.h>

#include "frame_estimation.h"

/* Wall-clock seconds (monotonic) */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

int main(int argc, char *argv[])
{
    if (argc != 4) {
        fprintf(stderr,
                "Usage: %s <prev.pgm> <curr.pgm> <search_radius>\n",
                argv[0]);
        return 1;
    }

    const int R = atoi(argv[3]);
    if (R <= 0) {
        fprintf(stderr, "Error: search_radius must be > 0\n");
        return 1;
    }

    /* ---- Load frames (outside timed region) ---- */
    int pw, ph, cw, ch;
    uint8_t *prev = load_pgm(argv[1], &pw, &ph);
    if (!prev) return 1;
    uint8_t *curr = load_pgm(argv[2], &cw, &ch);
    if (!curr) { free(prev); return 1; }

    if (pw != cw || ph != ch) {
        fprintf(stderr, "Error: frame size mismatch (%dx%d vs %dx%d)\n",
                pw, ph, cw, ch);
        free(prev); free(curr);
        return 1;
    }

    const int w = pw, h = ph;
    if (w % BLOCK_SIZE != 0 || h % BLOCK_SIZE != 0) {
        fprintf(stderr, "Error: dimensions must be multiples of %d "
                        "(got %dx%d)\n", BLOCK_SIZE, w, h);
        free(prev); free(curr);
        return 1;
    }

    const int nb  = total_blocks(w, h);
    const int ntc = block_cols(w);
    const int ntr = block_rows(h);

    MotionResult *results = malloc(sizeof(MotionResult) * nb);
    if (!results) {
        fprintf(stderr, "Error: malloc failed for results\n");
        free(prev); free(curr);
        return 1;
    }

    /* ---- Timed region: parallel block matching ---- */
    int nthreads = 0;
    double t0 = now_sec();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int idx = 0; idx < nb; idx++) {
        if (idx == 0)
            nthreads = omp_get_num_threads();
        estimate_blocks(prev, curr, w, h, R, idx, idx + 1, &results[idx]);
    }

    double t1 = now_sec();

    /* ---- Output ---- */
    printf("OpenMP motion estimation\n");
    printf("  frame        : %d x %d\n", w, h);
    printf("  blocks       : %d (%d cols x %d rows)\n", nb, ntc, ntr);
    printf("  search radius: +/-%d\n", R);
    printf("  threads      : %d\n", nthreads);
    printf("  elapsed      : %.9f s\n", t1 - t0);
    printf("---\n");
    printf("%8s %6s %6s %6s %6s %12s\n",
           "idx", "bx", "by", "dx", "dy", "sad");
    for (int idx = 0; idx < nb; idx++) {
        int by = idx / ntc;
        int bx = idx % ntc;
        printf("%8d %6d %6d %6d %6d %12u\n",
               idx, bx, by,
               (int)results[idx].dx,
               (int)results[idx].dy,
               results[idx].sad);
    }

    free(results);
    free(prev);
    free(curr);
    return 0;
}