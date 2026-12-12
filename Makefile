CC = gcc
MPICC ?= mpicc
CFLAGS = -std=c11 -O2 -Wall

# Sequential build
sequential: frame_estimation.c sequential.c frame_estimation.h
	$(CC) $(CFLAGS) -o sequential frame_estimation.c sequential.c

# OpenMP build
openmp: frame_estimation.c openmp.c frame_estimation.h
	$(CC) $(CFLAGS) -fopenmp -o openmp frame_estimation.c openmp.c

# MPI build
mpi: frame_estimation.c mpi.c frame_estimation.h
	$(MPICC) $(CFLAGS) -o mpi frame_estimation.c mpi.c

test_indexing: frame_estimation.c test_indexing.c frame_estimation.h
	$(CC) $(CFLAGS) -o test_indexing frame_estimation.c test_indexing.c

# Clean
clean:
	rm -f sequential openmp mpi test_indexing generate_frames

.PHONY: clean

# Deterministic PGM input generator (no external dependencies)
generate_frames: generate_frames.c
	$(CC) $(CFLAGS) -o generate_frames generate_frames.c
