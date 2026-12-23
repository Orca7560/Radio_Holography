#!/usr/bin/env bash
# Linux / WSL. Use the same stationary ONs as the 184F analysis.
set -euo pipefail
if (( $# < 2 || $# > 5 )); then
    echo "Usage: bash mc_native/run_184f.sh beam_184F.txt OUTPUT [trials [backend [seed]]]" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
trials=${3:-300}
backend=${4:-fortran}
seed=${5:-42}
if [[ ! -f "$1" || -z "$2" ]]; then
    echo "Specify a beam file and an output directory." >&2
    exit 2
fi
case "$backend" in
    cpp|fortran|rust) make -C "$root/mc_native" "$backend" ;;
    auto|numpy) ;;
    *) echo "Choose cpp, fortran, rust, numpy or auto." >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
export HOLOGRAPHY_MC_WORKERS=${HOLOGRAPHY_MC_WORKERS:-8}
exec python3 "$root/Holography.py" --input "$1" --output "$2" \
    --antenna 32 --scan-axis az --meas-elevation 57 --exclude-center-crossings \
    --mc-trials "$trials" --mc-seed "$seed" --mc-snr-definition mean-amplitude \
    --mc-backend "$backend" --mc-save-inputs
