#!/usr/bin/env bash
# Run from the source directory or invoke by path. No Python required.
set -euo pipefail
export LC_ALL=C
cd -- "$(dirname -- "$0")"

usage() {
    echo "Usage: $0 test|bench [all|omp|mpi] [new-output-directory]" >&2
    exit 2
}
[[ $# -ge 1 && $# -le 3 ]] || usage
job=$1; mode=${2:-all}
[[ $job == test || $job == bench ]] || usage
[[ $mode == all || $mode == omp || $mode == mpi ]] || usage
out=${3:-results/${job}-$(date +%Y%m%d-%H%M%S)}
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out" # Never overwrite prior experiments.
mkdir -- "$out/frames" "$out/raw"

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
export OMP_PLACES=${OMP_PLACES:-cores}
read -r -a launcher <<< "${MPI_LAUNCHER:-mpirun}"
np_flag=${MPI_NP_FLAG:--np}

# Force recompilation, so all drivers use the same current compiler options.
targets=(sequential generate_frames test_indexing)
[[ $mode == mpi ]] || targets+=(openmp)
[[ $mode == omp ]] || targets+=(mpi)
make -B "${targets[@]}" 2>&1 | tee "$out/build.log"
{
    date -Is
    hostname
    uname -a
    command -v lscpu >/dev/null && lscpu || true
    command -v git >/dev/null && git rev-parse HEAD 2>/dev/null || true
    gcc --version | head -n 1 || true
    if [[ $mode != omp ]]; then
        "${launcher[0]}" --version 2>&1 || true
        mpicc --version 2>&1 || true
        printf 'MPI launcher: %s %s\n' "${launcher[*]}" "$np_flag"
    fi
    env | sort | grep -E '^(OMP_|SLURM_|PBS_|LSB_|OMPI_|PMI_|MPICH_)' || true
} > "$out/environment.txt"

run() {
    local impl=$1 workers=$2 prev=$3 curr=$4 radius=$5
    case $impl in
        sequential) ./sequential "$prev" "$curr" "$radius" ;;
        openmp) OMP_NUM_THREADS=$workers ./openmp "$prev" "$curr" "$radius" ;;
        mpi) "${launcher[@]}" "$np_flag" "$workers" ./mpi "$prev" "$curr" "$radius" ;;
    esac
}

# Check actual worker count and extract all six fields for each result row.
# Validate row order, bounds and SAD range independently of the reference.
extract() {
    local file=$1 w=$2 h=$3 radius=$4 impl=$5 workers=$6
    awk -v w="$w" -v h="$h" -v r="$radius" -v impl="$impl" -v p="$workers" '
      BEGIN { cols=w/16; expected=cols*(h/16) }
      /^[[:space:]]*(threads|MPI ranks)[[:space:]]*:/ { actual=$NF; seen++ }
      $1 ~ /^[0-9]+$/ && NF==6 {
        for (i=1;i<=6;i++) if ($i !~ /^-?[0-9]+$/) bad=1
        if ($1!=n || $2!=n%cols || $3!=int(n/cols) ||
            $4 < -r || $4 > r || $5 < -r || $5 > r ||
            $2*16+$4 < 0 || $2*16+$4+16 > w ||
            $3*16+$5 < 0 || $3*16+$5+16 > h ||
            $6 < 0 || $6 > 65280) bad=1
        printf "%d %d %d %d %d %d\n",$1,$2,$3,$4,$5,$6
        n++
      }
      END { if (n!=expected || bad || (impl!="sequential" && (seen!=1 || actual!=p))) exit 1 }
    ' "$file" > "$file.vectors" || { echo "Invalid results or worker count: $file" >&2; return 1; }
}

known_answer() {
    local file=$1 w=$2 h=$3 radius=$4 dx=$5 dy=$6 pattern=$7
    awk -v w="$w" -v h="$h" -v r="$radius" -v dx="$dx" -v dy="$dy" -v pattern="$pattern" '
      {
        x=$2*16; y=$3*16
        if (pattern=="uniform") {
          ex=(x<r ? -x : -r); ey=(y<r ? -y : -r)
          checked++; if ($4!=ex || $5!=ey || $6!=0) bad=1
        } else if (x+dx>=0 && x+dx+16<=w && y+dy>=0 && y+dy+16<=h) {
          checked++; if ($4!=dx || $5!=dy || $6!=0) bad=1
        }
      }
      END { if (!checked || bad) exit 1; printf "  Known-answer blocks: %d\n",checked }
    ' "$file.vectors"
}

compare() {
    cmp -s "$1.vectors" "$2.vectors" || { echo "Mismatch: $1 vs $2" >&2; diff -u "$1.vectors" "$2.vectors" | head -n 30 || true; return 1; }
}

if [[ $job == test ]]; then
    ./test_indexing | tee "$out/indexing.log"
    # 80x80 gives 25 blocks: uneven for 3/4/8 ranks. 16x16 gives one block.
    while read -r name w h dx dy radius pattern; do
        prev=$out/frames/$name-prev.pgm; curr=$out/frames/$name-curr.pgm
        ./generate_frames "$w" "$h" "$dx" "$dy" "$pattern" "$prev" "$curr"
        ref=$out/raw/$name-sequential.log
        run sequential 1 "$prev" "$curr" "$radius" > "$ref" 2> "$ref.err"
        extract "$ref" "$w" "$h" "$radius" sequential 1
        echo "Testing $name"
        known_answer "$ref" "$w" "$h" "$radius" "$dx" "$dy" "$pattern"
        if [[ $mode != mpi ]]; then
            for p in 1 4; do
                file=$out/raw/$name-openmp-$p.log
                run openmp "$p" "$prev" "$curr" "$radius" > "$file" 2> "$file.err"
                extract "$file" "$w" "$h" "$radius" openmp "$p"
                compare "$ref" "$file"
            done
        fi
        if [[ $mode != omp ]]; then
            for p in 1 3 4; do
                file=$out/raw/$name-mpi-$p.log
                run mpi "$p" "$prev" "$curr" "$radius" > "$file" 2> "$file.err"
                extract "$file" "$w" "$h" "$radius" mpi "$p"
                compare "$ref" "$file"
            done
        fi
        echo "PASS: $name"
    done <<'CASES'
identical 80 80 0 0 8 texture
horizontal 80 80 -5 0 8 texture
vertical 80 80 0 6 8 texture
diagonal 80 80 5 -7 8 texture
radius8 80 80 -8 8 8 texture
radius16 80 80 16 -16 16 texture
uniform 80 80 0 0 16 uniform
oneblock 16 16 0 0 16 texture
CASES
    ./generate_frames 17 16 0 0 texture "$out/frames/bad-prev.pgm" "$out/frames/bad-curr.pgm"
    printf 'P5\n80 80\n255\n' > "$out/frames/truncated.pgm"
    valid=$out/frames/identical-prev.pgm
    invalid=(dimensions mismatch missing truncated radius)
    impls=(sequential)
    [[ $mode == mpi ]] || impls+=(openmp)
    [[ $mode == omp ]] || impls+=(mpi)
    for impl in "${impls[@]}"; do
        if [[ $impl == mpi ]]; then cmd=("${launcher[@]}" "$np_flag" 3 ./mpi); else cmd=(./"$impl"); fi
        for name in "${invalid[@]}"; do
            case $name in
                dimensions) args=("$out/frames/bad-prev.pgm" "$out/frames/bad-curr.pgm" 8) ;;
                mismatch) args=("$valid" "$out/frames/bad-curr.pgm" 8) ;;
                missing) args=("$out/frames/does-not-exist.pgm" "$valid" 8) ;;
                truncated) args=("$out/frames/truncated.pgm" "$valid" 8) ;;
                radius) args=("$valid" "$valid" 0) ;;
            esac
            rc=0
            timeout -k 5s 30s "${cmd[@]}" "${args[@]}" > "$out/raw/invalid-$impl-$name.log" 2>&1 || rc=$?
            if [[ $rc -eq 0 || $rc -ge 124 ]]; then echo "FAIL: invalid $name ($impl), exit $rc" >&2; exit 1; fi
            grep -q 'Error:' "$out/raw/invalid-$impl-$name.log" || { echo "Missing expected error: $impl $name" >&2; exit 1; }
            echo "PASS: $impl rejects $name"
        done
    done
    echo "PASS: all $mode correctness checks; logs: $out"
    exit 0
fi

# Benchmark defaults match the planned full-HD (cropped) / 4K experiment.
# Override for a smoke test with RESOLUTIONS=80x80 RADII=8 WORKERS='1 4' REPS=1.
read -r -a resolutions <<< "${RESOLUTIONS:-1920x1072 3840x2160}"
read -r -a radii <<< "${RADII:-8 16}"
read -r -a workers <<< "${WORKERS:-1 4 8 16}"
reps=${REPS:-3}
[[ $reps =~ ^[1-9][0-9]*$ ]] || usage
printf 'implementation,width,height,radius,workers,trial,seconds\n' > "$out/timings.csv"

record() {
    local impl=$1 w=$2 h=$3 r=$4 p=$5 trial=$6 file=$7
    local seconds
    seconds=$(awk '/^[[:space:]]*elapsed[[:space:]]*:/ {t=$3; n++} END {if(n!=1 || t !~ /^[0-9]+\.[0-9]+$/ || t+0<=0) exit 1; print t}' "$file")
    printf '%s,%s,%s,%s,%s,%s,%s\n' "$impl" "$w" "$h" "$r" "$p" "$trial" "$seconds" | tee -a "$out/timings.csv"
}

for resolution in "${resolutions[@]}"; do
    [[ $resolution =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || usage
    w=${BASH_REMATCH[1]}; h=${BASH_REMATCH[2]}
    (( w % 16 == 0 && h % 16 == 0 )) || usage
    prev=$out/frames/$resolution-prev.pgm; curr=$out/frames/$resolution-curr.pgm
    ./generate_frames "$w" "$h" 5 -7 texture "$prev" "$curr"
    for r in "${radii[@]}"; do
        [[ $r =~ ^[1-9][0-9]*$ ]] && (( r >= 7 && r <= 32767 )) || usage
        prefix=$out/raw/$resolution-r$r
        ref=$prefix-sequential-1-t1.log
        for ((trial=1; trial<=reps; trial++)); do
            file=$prefix-sequential-1-t$trial.log
            run sequential 1 "$prev" "$curr" "$r" > "$file" 2> "$file.err"
            extract "$file" "$w" "$h" "$r" sequential 1
            if ((trial==1)); then known_answer "$file" "$w" "$h" "$r" 5 -7 texture; else compare "$ref" "$file"; fi
            record sequential "$w" "$h" "$r" 1 "$trial" "$file"
            for p in "${workers[@]}"; do
                [[ $p =~ ^[1-9][0-9]*$ ]] || usage
                for impl in openmp mpi; do
                    [[ $mode == omp && $impl == mpi || $mode == mpi && $impl == openmp ]] && continue
                    file=$prefix-$impl-$p-t$trial.log
                    run "$impl" "$p" "$prev" "$curr" "$r" > "$file" 2> "$file.err"
                    extract "$file" "$w" "$h" "$r" "$impl" "$p"
                    compare "$ref" "$file"
                    record "$impl" "$w" "$h" "$r" "$p" "$trial" "$file"
                done
            done
        done
    done
done
# Mean and sample standard deviation; derive speedup/efficiency against the
# sequential mean on the same run, resolution and search radius.
awk -F, 'NR>1 {
    k=$1 FS $2 FS $3 FS $4 FS $5; b=$2 FS $3 FS $4;
    n[k]++; d=$7-mean[k]; mean[k]+=d/n[k]; m2[k]+=d*($7-mean[k]);
    if ($1=="sequential") base[b]=k;
}
END {
    print "implementation,width,height,radius,workers,trials,mean_seconds,sample_sd_seconds,speedup,efficiency_pct,blocks_per_second";
    for (k in n) {
        split(k,a,FS); b=a[2] FS a[3] FS a[4];
        s=mean[base[b]]/mean[k]; sd=(n[k]>1 ? sqrt(m2[k]/(n[k]-1)) : 0);
        printf "%s,%d,%.9f,%.9f,%.6f,%.3f,%.3f\n",k,n[k],mean[k],sd,s,100*s/a[5],a[2]*a[3]/256/mean[k];
    }
}' "$out/timings.csv" > "$out/summary.unsorted"
{ head -n 1 "$out/summary.unsorted"; tail -n +2 "$out/summary.unsorted" | sort -t, -k2,2n -k3,3n -k4,4n -k1,1 -k5,5n; } > "$out/summary.csv"
rm "$out/summary.unsorted"
echo "PASS: all benchmark vectors match; results: $out"
