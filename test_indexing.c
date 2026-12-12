#include <stdio.h>
#include <stdint.h>
#include "frame_estimation.h"

int main(void)
{
    enum { W = 64, H = 64, NB = 16 };
    uint8_t frame[W * H] = {0};
    MotionResult all[NB];
    MotionResult partial[5];
    const MotionResult guard = {123, -123, 123456u};
    for (int i = 0; i < 5; i++) partial[i] = guard;

    estimate_blocks(frame, frame, W, H, 8, 0, NB, all);
    estimate_blocks(frame, frame, W, H, 8, 5, 8, &partial[1]);

    for (int i = 0; i < NB; i++) {
        int expected_dx = i % 4 == 0 ? 0 : -8;
        int expected_dy = i / 4 == 0 ? 0 : -8;
        if (all[i].dx != expected_dx || all[i].dy != expected_dy ||
            all[i].sad != 0) {
            fprintf(stderr, "FAIL: unexpected uniform-frame result at %d\n", i);
            return 1;
        }
    }
    for (int i = 0; i < 3; i++) {
        if (partial[i+1].dx != all[i+5].dx ||
            partial[i+1].dy != all[i+5].dy ||
            partial[i+1].sad != all[i+5].sad) {
            fprintf(stderr, "FAIL: local indexing at %d\n", i);
            return 1;
        }
    }
    for (int i = 0; i < 5; i += 4) {
        if (partial[i].dx != guard.dx || partial[i].dy != guard.dy ||
            partial[i].sad != guard.sad) {
            fprintf(stderr, "FAIL: guard overwritten\n");
            return 1;
        }
    }
    puts("PASS: deterministic tie-breaking and local result indexing");
    return 0;
}
