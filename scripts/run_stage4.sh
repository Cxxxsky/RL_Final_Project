#!/usr/bin/env bash
# Run from a checkout with the overlay applied; each invocation uses a fresh output.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${NERO_PYTHON:-python3}
backend=${NERO_BACKEND:-mujoco}
if [[ $# == 0 ]]; then set -- A B C D; fi
models=()
for group in "$@"; do
    case "$group" in A|B|C|D) ;; *) echo "Unknown group $group" >&2; exit 2;; esac
    for seed in 0 1 2; do
        model="checkpoints/group_${group}/seed_${seed}.npz"
        if [[ ! -f "$model" ]]; then echo "Missing checkpoint: $model" >&2; exit 1; fi
        models+=("$model")
    done
done
output_root=${NERO_RESULTS:-results/stage4}
mkdir -p "$output_root"
dest=$(mktemp -d "$output_root/run.XXXXXX")
echo "Result directory: $dest"
"$py" -m eval.held_out --backend "$backend" --models "${models[@]}" --out "$dest/test"
"$py" -m eval.held_out --backend "$backend" --models "${models[@]}" --episodes 50 --first-seed 70000 --out "$dest/validation"
"$py" -m eval.plot_results "$dest/test/summary.csv" "$dest/comparison.png"
"$py" -m eval.learning_efficiency --groups "$@" --out "$dest"
name=representative_provisional.json
if [[ ${#models[@]} -eq 12 ]]; then name=best_for_real.json; fi
"$py" -m eval.select_for_real "$dest/validation" "$dest/test" "$dest/$name"
"$py" scripts/verify_stage4.py --results "$dest" --groups "$@"
