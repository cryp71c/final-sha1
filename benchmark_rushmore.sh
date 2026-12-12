#!/usr/bin/env bash
# CSC 718: run the existing correctness and timing harness on Rushmore.
# Usage: bash benchmark_rushmore.sh [all|mpi|omp]
# Default: all on Washington. For a separate multicore OpenMP VM, run
# 'mpi' from RushmoreNFS, then 'omp' on the multicore VM.
set -euo pipefail
export LC_ALL=C
cd -- "$(dirname -- "$0")"

hosts=(Washington Jefferson Lincoln Roosevelt)
mpi_launch() {
    [[ $# -ge 3 && $1 == -np && $2 =~ ^(1|3|4|8|16)$ ]] || {
        echo 'Unsupported MPI launcher arguments' >&2; return 2;
    }
    local p=$2 ppn=1 count=4 list
    shift 2
    if (( p < 4 )); then count=$p; else ppn=$((p/4)); fi
    list=$(IFS=,; echo "${hosts[*]:0:count}")
    exec mpirun -hosts "$list" -ppn "$ppn" -np "$p" "$@"
}
# run_experiments.sh invokes this same file as its MPI launcher.
if [[ ${1:-} == --mpi-launch ]]; then shift; mpi_launch "$@"; fi

mode=${1:-all}
[[ $# -le 1 && $mode =~ ^(all|mpi|omp)$ ]] || {
    echo "Usage: bash $0 [all|mpi|omp]" >&2; exit 2;
}
[[ -f run_experiments.sh && -f Makefile ]] || {
    echo 'Place this script beside run_experiments.sh and Makefile.' >&2; exit 1;
}

# Run MPI from a participating node so the sequential reference uses
# comparable hardware. The NFS path is shared by the cluster nodes.
if [[ $mode != omp && $(hostname -s) == RushmoreNFS ]]; then
    printf 'Switching to Washington for the platform-matched baseline.\n'
    printf -v remote 'cd %q && bash benchmark_rushmore.sh %q' "$PWD" "$mode"
    exec ssh -o BatchMode=yes -o ConnectTimeout=10 Washington "$remote"
fi

if [[ $mode != omp && $(hostname -s) != Washington ]]; then
    echo 'Launch MPI/all from RushmoreNFS or Washington; omp can run on its own VM.' >&2
    exit 1
fi

out="results/rushmore-${mode}-$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p results
mkdir "$out"
# Keep a persistent console log even if a later experiment fails.
exec > >(tee -a "$out/console.log") 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "FAILED (exit $rc); partial evidence retained in $out"; fi' EXIT

export MPI_LAUNCHER='bash ./benchmark_rushmore.sh --mpi-launch'
export MPI_NP_FLAG=-np
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export WORKERS='4 8 16' REPS=3 RESOLUTIONS='1920x1072 3840x2160' RADII='8 16'

{
    date -Is
    hostname
    uname -a
    lscpu
    printf 'Available logical CPUs: '; nproc
    gcc --version
    make --version | head -n 1
    git rev-parse HEAD 2>/dev/null || true
    git status --short 2>/dev/null || true
    printf '\nWORKERS=%s\nREPS=%s\nRESOLUTIONS=%s\nRADII=%s\n' "$WORKERS" "$REPS" "$RESOLUTIONS" "$RADII"
    printf 'OMP_DYNAMIC=%s\nOMP_PROC_BIND=%s\nOMP_PLACES=%s\n' "$OMP_DYNAMIC" "$OMP_PROC_BIND" "$OMP_PLACES"
    printf 'MPI_LAUNCHER=%s\n' "$MPI_LAUNCHER"
} > "$out/setup.txt"

if [[ $mode != mpi ]] && (( $(nproc) < 16 )); then
    printf '\nWARNING: OpenMP uses %s available logical CPUs; larger teams oversubscribe.\n' "$(nproc)" | tee "$out/openmp-limitation.txt"
    echo 'These runs measure oversubscription, not scaling across additional cores.' | tee -a "$out/openmp-limitation.txt"
fi

if [[ $mode != omp ]]; then
    command -v mpicc >/dev/null
    command -v mpirun >/dev/null
    mpirun --version > "$out/mpi-version.txt" 2>&1
    # Use the exact same launcher as the correctness and benchmark runs.
    for p in 4 8 16; do
        echo "=== MPI placement: $p ranks ===" | tee -a "$out/placement.txt"
        timeout -k 5s 60s bash ./benchmark_rushmore.sh --mpi-launch -np "$p" hostname > "$out/hosts-$p.txt"
        sort "$out/hosts-$p.txt" | uniq -c | tee -a "$out/placement.txt"
        for host in "${hosts[@]}"; do
            actual=$(awk -v h="$host" '$0==h {n++} END {print n+0}' "$out/hosts-$p.txt")
            [[ $actual -eq $((p/4)) ]] || { echo "Unexpected placement for $host" >&2; exit 1; }
        done
        [[ $(wc -l < "$out/hosts-$p.txt") -eq $p ]]
    done
    # Record one CPU count and hardware identity from each participating VM.
    timeout -k 5s 60s bash ./benchmark_rushmore.sh --mpi-launch -np 4 bash -c \
        'printf "%s CPUs=%s\n" "$(hostname)" "$(nproc)"; lscpu | grep "Model name:"' \
        > "$out/node-hardware.txt"
    cat "$out/node-hardware.txt"
fi

# Existing harness checks known answers, invalid input and exact equivalence.
# It also retains raw timings, vectors and error logs for every benchmark.
echo '=== Correctness ==='
bash run_experiments.sh test "$mode" "$out/correctness"
echo '=== Full performance study ==='
bash run_experiments.sh bench "$mode" "$out/performance"

# Include the measured data and execution evidence, not the regenerated PGM
# inputs or duplicate vectors. Full raw outputs remain in results/.
# Archives are separate from the directory and never overwrite older runs.
archive="$out-evidence.tar.gz"
tar -czf "$archive" --exclude='*/frames' --exclude='*.vectors' -C results "$(basename "$out")"
printf '\nCOMPLETE\nSummary: %s/performance/summary.csv\nEvidence archive: %s\n' "$out" "$archive"
