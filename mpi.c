#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <mpi.h>

#include "frame_estimation.h"

/*
 * MPI motion-estimation driver.
 *
 * Usage: mpirun -np P ./mpi <prev.pgm> <curr.pgm> <search_radius>
 *
 * Rank 0 loads the PGM files, then broadcasts the pixel data to all
 * ranks.  Block indices are partitioned into contiguous ranges.
 * Each rank calls estimate_blocks() for its local range, then the
 * results are gathered back to rank 0 via MPI_Gatherv.
 *
 * The timed region includes the MPI_Bcast of frame data and the
 * MPI_Gatherv of results, since both are necessary communication.
 * File I/O on rank 0 is excluded.
 */
int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 4) {
        if (rank == 0)
            fprintf(stderr,
                    "Usage: mpirun -np P %s <prev.pgm> <curr.pgm> <search_radius>\n",
                    argv[0]);
        MPI_Finalize();
        return 1;
    }

    int R = atoi(argv[3]);
    if (R <= 0) {
        if (rank == 0)
            fprintf(stderr, "Error: search_radius must be > 0\n");
        MPI_Finalize();
        return 1;
    }

    /* ---- Load frames on rank 0 ---- */
    int w = 0, h = 0;
    size_t npx = 0;
    uint8_t *prev = NULL, *curr = NULL;

    if (rank == 0) {
        prev = load_pgm(argv[1], &w, &h);
        if (!prev) { MPI_Abort(MPI_COMM_WORLD, 1); return 1; }
        int cw, ch;
        curr = load_pgm(argv[2], &cw, &ch);
        if (!curr) { free(prev); MPI_Abort(MPI_COMM_WORLD, 1); return 1; }
        if (w != cw || h != ch) {
            fprintf(stderr, "Error: frame size mismatch (%dx%d vs %dx%d)\n",
                    w, h, cw, ch);
            free(prev); free(curr);
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        if (w % BLOCK_SIZE != 0 || h % BLOCK_SIZE != 0) {
            fprintf(stderr, "Error: dimensions must be multiples of %d "
                            "(got %dx%d)\n", BLOCK_SIZE, w, h);
            free(prev); free(curr);
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        npx = (size_t)w * (size_t)h;
    }

    /* Broadcast frame dimensions */
    int dims[2] = { w, h };
    MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
    w = dims[0];
    h = dims[1];
    npx = (size_t)w * (size_t)h;

    /* Non-root ranks allocate, then receive pixel data */
    if (rank != 0) {
        prev = malloc(npx);
        if (!prev) {
            fprintf(stderr, "Error: malloc failed for prev on rank %d\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        curr = malloc(npx);
        if (!curr) {
            fprintf(stderr, "Error: malloc failed for curr on rank %d\n", rank);
            free(prev);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    const int nb  = total_blocks(w, h);
    const int ntc = block_cols(w);

    /*
     * Partition contiguous block ranges.
     * First `remainder` ranks get (base+1) blocks, the rest get `base`.
     */
    int base      = nb / size;
    int remainder = nb % size;
    int local_n   = base + (rank < remainder ? 1 : 0);
    int local_start;
    if (rank < remainder)
        local_start = rank * (base + 1);
    else
        local_start = remainder * (base + 1) + (rank - remainder) * base;

    MotionResult *local_results = malloc(sizeof(MotionResult) * (local_n > 0 ? local_n : 1));
    if (!local_results) {
        fprintf(stderr, "Error: malloc failed for local results on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Rank 0: build byte-count arrays for Gatherv (datatype is MPI_BYTE) */
    int *recvcounts = NULL;
    int *displs     = NULL;
    MotionResult *all_results = NULL;

    if (rank == 0) {
        recvcounts = malloc(sizeof(int) * size);
        displs     = malloc(sizeof(int) * size);
        all_results = malloc(sizeof(MotionResult) * nb);
        if (!recvcounts || !displs || !all_results) {
            fprintf(stderr, "Error: malloc failed on rank 0\n");
            /* Clean up all allocated memory before abort */
            if (recvcounts) free(recvcounts);
            if (displs) free(displs);
            if (all_results) free(all_results);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int off = 0;
        for (int r = 0; r < size; r++) {
            int cnt = base + (r < remainder ? 1 : 0);
            recvcounts[r] = cnt * (int)sizeof(MotionResult);
            displs[r]     = off * (int)sizeof(MotionResult);
            off += cnt;
        }
    }

    /* ---- Timed region ---- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    /* Broadcast frame pixel data (necessary communication) */
    MPI_Bcast(prev, (int)npx, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(curr, (int)npx, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    /* Local block matching */
    estimate_blocks(prev, curr, w, h, R, local_start, local_start + local_n,
                    local_results);

    /* Gather results to rank 0 (byte counts) */
    MPI_Gatherv(local_results, local_n * (int)sizeof(MotionResult), MPI_BYTE,
                all_results, recvcounts, displs, MPI_BYTE,
                0, MPI_COMM_WORLD);

    double local_elapsed = MPI_Wtime() - t0;
    double elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    /* ---- Output (rank 0 only) ---- */
    if (rank == 0) {
        printf("MPI motion estimation\n");
        printf("  frame        : %d x %d\n", w, h);
        printf("  blocks       : %d (%d cols x %d rows)\n",
               nb, ntc, block_rows(h));
        printf("  search radius: +/-%d\n", R);
        printf("  MPI ranks    : %d\n", size);
        printf("  elapsed      : %.9f s\n", elapsed);
        printf("---\n");
        printf("%8s %6s %6s %6s %6s %12s\n",
               "idx", "bx", "by", "dx", "dy", "sad");
        for (int idx = 0; idx < nb; idx++) {
            int by = idx / ntc;
            int bx = idx % ntc;
            printf("%8d %6d %6d %6d %6d %12u\n",
                   idx, bx, by,
                   (int)all_results[idx].dx,
                   (int)all_results[idx].dy,
                   all_results[idx].sad);
        }
        free(recvcounts);
        free(displs);
        free(all_results);
    }

    free(local_results);
    free(prev);
    free(curr);
    MPI_Finalize();
    return 0;
}
