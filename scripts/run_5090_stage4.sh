#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export NERO_ROOT=${NERO_ROOT:-/mnt/afs/260010166/nero_rl}
out=$(mktemp -d "$NERO_ROOT/runs/stage4-bb75a28-XXXXXX")
exec > >(tee "$out/run.log") 2>&1
trap 'rc=$?; echo "$rc" > "$out/exit-code"' EXIT
export NERO_PYTHON="$NERO_ROOT/envs/ngc2506-py312-v1/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,driver_version --format=csv | tee "$out/gpu.csv"
grep -q '5090' "$out/gpu.csv"
source "$NERO_ROOT/artifacts/activate_egl.sh"
"$NERO_PYTHON" -m deploy.check_renderer | tee "$out/renderer.txt"
grep -q '5090' "$out/renderer.txt"
"$NERO_PYTHON" -m scripts.check_stage4_alignment
"$NERO_PYTHON" -m scripts.check_stage4_friction
"$NERO_PYTHON" scripts/verify_stage3.py
NERO_RESULTS="$out/mujoco" NERO_BACKEND=mujoco bash scripts/run_stage4.sh A B C D
selected=("$out"/mujoco/run.*/best_for_real.json)
for group in group_A group_B group_C group_D; do
    model=$("$NERO_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["checkpoint"])' "${selected[0]}" "$group")
    "$NERO_PYTHON" -m deploy.replay_top_cam --model "$model" --seed 50008 --out "$out/replay_$group"
done
echo "NERO_STAGE4_COMPLETE"
