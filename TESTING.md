# Motion estimation testing

All tests use the C11 programs, GNU make, Bash and standard Linux command-line utilities. MPI also requires the school's MPI compiler and launcher. Run inside an appropriate scheduler allocation on Rushmore; do not benchmark on a shared login node. Use dedicated cores where possible, and record the allocation and MPI rank placement in the report.

## Correctness

```sh
bash run_experiments.sh test all
```

`omp` runs sequential/OpenMP without an MPI installation; `mpi` runs sequential/MPI. The known-answer tests check identical frames, horizontal/vertical/diagonal translations, displacements at both search-radius limits, uniform-frame ties and the single-block case. The 25-block cases test uneven division among MPI ranks; the one-block case exercises ranks with no assigned blocks. Result coordinates, search bounds, SAD range and actual worker counts are validated. All six output fields must agree across implementations. The test also checks invalid dimensions, mismatched frames, missing/truncated inputs, and zero search radius. A timeout detects hangs in invalid-input tests. Border blocks without a valid ground-truth translation are checked for valid result bounds and cross-implementation agreement, not a known motion vector.

## Performance

```sh
bash run_experiments.sh bench all
```

Default matrix: 1920x1072 (eight rows shorter than 1080p to accommodate 16x16 blocks) and 3840x2160, search radii 8 and 16, sequential baseline and 1/4/8/16 OpenMP threads and MPI ranks, three trials. This is 108 runs. Frames are deterministic synthetic grayscale textures with backward translation (+5,-7); they are not real video frames. Every run's vectors and SAD are compared to the corresponding sequential reference. The dimensions are generated directly rather than cropped from an actual 1080p file.

To run just one parallel implementation, replace `all` with `omp` or `mpi`. Each mode collects its own sequential baseline. Use the same machine for all implementations when feasible. Never calculate cross-machine speedup from a different sequential baseline.

The default launcher is `mpirun -np`. Set `MPI_LAUNCHER` and `MPI_NP_FLAG` for the cluster's supported launch mechanism and allocation (for example `MPI_LAUNCHER=srun MPI_NP_FLAG=-n` only if the cluster supports direct MPI launching with srun). Launcher options may be provided as whitespace-separated arguments in `MPI_LAUNCHER`. OpenMP defaults to `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, and disables dynamic team sizing. Do not request more workers than allocated CPUs; verify actual MPI placement separately with the school's launcher. To restrict a smoke test:

```sh
RESOLUTIONS=80x80 RADII=8 WORKERS='1 4' REPS=1 bash run_experiments.sh bench omp
```

The full run retains raw outputs, normalized vectors, generated inputs, build logs and local environment metadata in `results/bench-<timestamp>/`. `timings.csv` contains every individual trial; `summary.csv` contains mean, sample standard deviation (0 for a single trial), speedup, efficiency in percent and blocks per second. Speedup uses mean sequential time divided by mean implementation time; efficiency divides speedup by worker count. The programs exclude file I/O, result printing and allocations from timing. OpenMP includes the parallel region; MPI includes pixel broadcasts, local matching and result gathering, measured by the maximum rank elapsed time, excluding MPI startup, metadata exchange and the timing reduction. Do not describe these as full end-to-end timings or independently measured communication times.

For analysis, share the two CSV files, environment metadata, build log, correctness outcomes, and your actual scheduler allocation/rank layout. Keep raw outputs available as supporting evidence. The full final grading rubric has not been supplied with these sources; verify that the final report covers any additional requirements.
