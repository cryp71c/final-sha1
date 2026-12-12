#!/usr/bin/env bash
# CSC 718: run the existing correctness and timing harness on Rushmore.
# Usage: bash benchmark_rushmore.sh [all|mpi|omp]
# Default: orchestrate all experiments from RushmoreNFS. Only the MPI
# executable and lightweight placement probes run on compute nodes.
# For a separate multicore OpenMP VM, run mpi on RushmoreNFS and omp there.
set -Eeuo pipefail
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
    exec mpirun -hosts "$list" -ppn "$ppn" -np "$p" "$@" </dev/null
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

# Keep builds, the harness, sequential baseline, and local OpenMP on NFS.
# The compute nodes need only the shared executable, MPI runtime and input.
if [[ $mode != omp && $(hostname -s) != RushmoreNFS ]]; then
    echo 'Launch MPI/all from RushmoreNFS; omp can run on its own VM.' >&2
    exit 1
fi

out="results/rushmore-${mode}-$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p results
mkdir "$out"
# Keep a persistent console log even if a later experiment fails.
exec > >(tee -a "$out/console.log") 2>&1
# The standalone findings file contains compact, actual execution evidence.
# The full archive retains original raw logs for audit/reanalysis.
findings="$out/findings.txt"
archive="$out-evidence.tar.gz"
started=$(date -Is)
finish() {
    local rc=$1 file section
    trap - EXIT
    set +e
    {
        printf 'CSC 718 FINAL PROJECT - MOTION ESTIMATION BENCHMARK EVIDENCE\n'
        printf 'Started: %s\nFinished: %s\nMode: %s\nExit status: %s\n' "$started" "$(date -Is)" "$mode" "$rc"
        if (( rc == 0 )); then echo 'Run status: COMPLETE'; else echo 'Run status: INCOMPLETE - do not treat partial data as a completed study'; fi
        printf '\n=== EXPERIMENTAL METHOD ===\n'
        echo 'C11; 16x16 blocks; exhaustive integer-pixel SAD; deterministic synthetic PGM inputs.'
        echo 'Benchmark motion vector (current to previous): (+5,-7).'
        echo '1920x1072 is generated directly to satisfy the 16-pixel block alignment; 3840x2160 is full 4K.'
        echo 'All benchmark results are checked against the sequential output; timing rows are recorded only after validation.'
        echo 'Times exclude file loading, explicit allocations and result printing. OpenMP includes its parallel region.'
        echo 'MPI includes pixel broadcasts, matching and result gathering; uses maximum rank time after a barrier.'
        echo 'MPI initialization, metadata exchange and timing reduction are excluded; communication time is not isolated.'
        echo 'Speedup = sequential mean / parallel mean; efficiency (%) = 100 * speedup / workers.'
        echo 'Sample SD uses n-1; throughput is blocks / mean seconds. No estimated performance results.'
        printf '\n=== EXECUTION COMMANDS ===\n'
        printf 'bash run_experiments.sh test %s %s/correctness\n' "$mode" "$out"
        printf 'bash run_experiments.sh bench %s %s/performance\n' "$mode" "$out"
        echo './sequential PREV.pgm CURR.pgm RADIUS'
        echo 'OMP_NUM_THREADS=P ./openmp PREV.pgm CURR.pgm RADIUS'
        echo 'mpirun -hosts Washington,Jefferson,Lincoln,Roosevelt -ppn P/4 -np P ./mpi PREV.pgm CURR.pgm RADIUS (P=4,8,16)'
        for section in failure.txt setup.txt mpi-version.txt node-hardware.txt placement.txt baseline-notes.txt openmp-limitation.txt correctness/build.log correctness/environment.txt correctness/indexing.log correctness-console.log performance/build.log performance/environment.txt performance-console.log performance/timings.csv performance/summary.csv; do
            printf '\n=== %s ===\n' "$section"
            if [[ -f "$out/$section" ]]; then cat "$out/$section"; else echo 'Not available (not selected or stage not reached).'; fi
        done
        printf '\n=== VALIDATED RAW OUTPUT HEADERS AND VECTOR DIGESTS ===\n'
        # Preserve original configuration/timing headers plus a digest of the full
        # normalized results; raw logs remain in the archive. Digests alone are not
        # a correctness proof: the harness performs exact comparisons.
        for file in "$out"/correctness/raw/*.log "$out"/performance/raw/*.log; do
            [[ -f "$file" ]] || continue
            printf '\n--- %s ---\n' "${file#"$out/"}"
            if [[ $(basename "$file") == invalid-* ]]; then
                cat "$file"
            else
                awk '/^---$/ {exit} {print}' "$file"
                if [[ -f "$file.vectors" ]]; then
                    printf 'Normalized vector rows: '; wc -l < "$file.vectors"
                    sha256sum "$file.vectors"
                fi
            fi
            if [[ -s "$file.err" ]]; then printf 'stderr:\n'; cat "$file.err"; fi
        done
        printf '\n=== DATA COUNTS ===\n'
        if [[ -f "$out/performance/timings.csv" ]]; then
            awk -F, 'NR>1 {n[$1]++; total++} END {for (k in n) printf "%s: %d recorded trials\n",k,n[k]; printf "Total: %d recorded trials\n",total+0}' "$out/performance/timings.csv"
        fi
        echo 'Retain the evidence archive for complete raw output and reproducibility.'
    } > "$findings"
    local report_rc=$?
    # Copy a convenient single-file artifact alongside the archive.
    cp -- "$findings" "$out-findings.txt"
    local copy_rc=$?
    # Stable transfer path; timestamped copies preserve every prior run.
    if ! cp -- "$findings" results/latest-findings.txt; then copy_rc=1; fi
    tar -czf "$archive" --exclude='*/frames' --exclude='*.vectors' -C results "$(basename "$out")"
    local archive_rc=$?
    if (( report_rc || copy_rc || archive_rc )); then
        echo 'WARNING: evidence packaging encountered an error; inspect the original results directory.' >&2
        (( rc != 0 )) || rc=1
    fi
    printf '\nRun exit status: %s\nFindings: %s-findings.txt\nTransfer copy: results/latest-findings.txt\nEvidence archive: %s\n' "$rc" "$out" "$archive"
    exit "$rc"
}
trap 'finish "$?"' EXIT
trap 'rc=$?; printf "Exit %s at line %s: %s\n" "$rc" "$LINENO" "$BASH_COMMAND" | tee -a "$out/failure.txt" >&2' ERR
trap 'exit 130' INT
trap 'exit 143' TERM

export MPI_LAUNCHER='bash ./benchmark_rushmore.sh --mpi-launch'
export MPI_NP_FLAG=-np
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export WORKERS="${WORKERS:-4 8 16}" REPS="${REPS:-3}"
export RESOLUTIONS="${RESOLUTIONS:-1920x1072 3840x2160}" RADII="${RADII:-8 16}"

{
    date -Is
    hostname
    uname -a
    lscpu
    printf 'Available logical CPUs: '; nproc
    gcc --version
    make --version | sed -n '1p'
    git rev-parse HEAD 2>/dev/null || true
    git status --short 2>/dev/null || true
    printf '\nWORKERS=%s\nREPS=%s\nRESOLUTIONS=%s\nRADII=%s\n' "$WORKERS" "$REPS" "$RESOLUTIONS" "$RADII"
    printf 'OMP_DYNAMIC=%s\nOMP_PROC_BIND=%s\nOMP_PLACES=%s\n' "$OMP_DYNAMIC" "$OMP_PROC_BIND" "$OMP_PLACES"
    printf 'MPI_LAUNCHER=%s\n' "$MPI_LAUNCHER"
    printf 'Sequential baseline and build host: %s\n' "$(hostname)"
    printf 'OpenMP host (if selected): %s\n' "$(hostname)"
    if [[ $mode != omp ]]; then
        echo 'MPI runs on Washington, Jefferson, Lincoln, Roosevelt.'
        echo 'Baseline is measured on RushmoreNFS, a separate VM; hardware comparability must be checked.'
        echo 'With one vCPU per worker VM, 8 and 16 ranks oversubscribe by 2x and 4x.'
    fi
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
        'printf "%s CPUs=%s\n" "$(hostname)" "$(nproc 2>/dev/null || echo unavailable)"; if command -v lscpu >/dev/null; then lscpu | grep "Model name:" || true; fi' \
        > "$out/node-hardware.txt" 2>&1 || echo 'WARNING: optional remote hardware probe failed; use separately verified hardware evidence.' | tee -a "$out/node-hardware.txt"
    cat "$out/node-hardware.txt"
    # Avoid silently treating different VM hardware as equivalent.
    local_model=$(lscpu | awk -F: '/^Model name:/ && !found {sub(/^[[:space:]]+/,"",$2); print $2; found=1}')
    printf 'Baseline CPU model: %s\n' "$local_model" > "$out/baseline-notes.txt"
    printf 'Baseline available CPUs: %s\n' "$(nproc)" >> "$out/baseline-notes.txt"
    if [[ $(grep -Fc -- "$local_model" "$out/node-hardware.txt" || true) -ne 4 ]] || [[ $(grep -c 'CPUs=1$' "$out/node-hardware.txt" || true) -ne 4 ]] || [[ $(nproc) -ne 1 ]]; then
        echo 'WARNING: CPU model or vCPU count could not be confirmed equivalent across VMs.' | tee -a "$out/baseline-notes.txt"
    else
        echo 'Reported CPU model and one-vCPU allocation match; VM scheduling and host contention may still differ.' | tee -a "$out/baseline-notes.txt"
    fi
fi

# Existing harness checks known answers, invalid input and exact equivalence.
# It also retains raw timings, vectors and error logs for every benchmark.
echo '=== Correctness ==='
bash run_experiments.sh test "$mode" "$out/correctness" 2>&1 | tee "$out/correctness-console.log"
echo '=== Full performance study ==='
bash run_experiments.sh bench "$mode" "$out/performance" 2>&1 | tee "$out/performance-console.log"

# The EXIT handler writes findings and packages evidence on success or failure.
echo 'COMPLETE: correctness and benchmark stages passed.'
