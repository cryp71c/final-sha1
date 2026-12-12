/* Produce reproducible binary PGM pairs with known backward motion. */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = 0x718c0deu;
static uint8_t pixel(void)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (uint8_t)(state >> 24);
}

static int number(const char *s, long min, long max, int *out)
{
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || !*s || *end || n < min || n > max) return 0;
    *out = (int)n;
    return 1;
}

static int write_pgm(const char *path, const uint8_t *data, int w, int h)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 0; }
    size_t n = (size_t)w * h;
    int ok = fprintf(f, "P5\n%d %d\n255\n", w, h) > 0;
    if (ok) ok = fwrite(data, 1, n, f) == n;
    if (fclose(f) != 0) ok = 0;
    if (!ok) fprintf(stderr, "Failed writing %s\n", path);
    return ok;
}

int main(int argc, char **argv)
{
    int w, h, dx, dy;
    if (argc != 8 || !number(argv[1], 1, 16384, &w) ||
        !number(argv[2], 1, 16384, &h) ||
        !number(argv[3], -32767, 32767, &dx) ||
        !number(argv[4], -32767, 32767, &dy) ||
        (strcmp(argv[5], "texture") && strcmp(argv[5], "uniform"))) {
        fprintf(stderr, "Usage: %s W H DX DY texture|uniform prev.pgm curr.pgm\n", argv[0]);
        return 1;
    }
    size_t n = (size_t)w * h;
    uint8_t *prev = malloc(n), *curr = malloc(n);
    if (!prev || !curr) { free(prev); free(curr); return 1; }
    int uniform = !strcmp(argv[5], "uniform");
    for (size_t i = 0; i < n; i++) prev[i] = uniform ? 127 : pixel();
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int px = x + dx, py = y + dy;
            curr[(size_t)y * w + x] = uniform ? 127 :
                (px >= 0 && px < w && py >= 0 && py < h ?
                 prev[(size_t)py * w + px] : pixel());
        }
    }
    int ok = write_pgm(argv[6], prev, w, h) && write_pgm(argv[7], curr, w, h);
    free(prev); free(curr);
    return ok ? 0 : 1;
}
