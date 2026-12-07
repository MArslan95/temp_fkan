#!/usr/bin/env bash
# Original greedy-block disjoint sweep, with fail-fast efficiency-report checks.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONUNBUFFERED=1

PYTHON_SCRIPT="${PYTHON_SCRIPT:-main.py}"
GPU_IDS="${GPU_IDS:-0}"
EPOCHS="${EPOCHS:-50}"
PREDICTION_MAP="${PREDICTION_MAP:-none}" # none | test | full
RUN_MODE="${RUN_MODE:-train}" # split_only | train

datasets=(HC HH TH QUH PI)
window_sizes=(12)
block_sizes=(32)
seeds=(42) # split seeds; model seed defaults to split seed

if [[ -n "${BLOCK_SIZES:-}" ]]; then read -r -a block_sizes <<< "$BLOCK_SIZES"; fi
if [[ -n "${SEEDS:-}" ]]; then read -r -a seeds <<< "$SEEDS"; fi

dl_method=PCA
number_of_bands=15
batch_size=56

case "$RUN_MODE" in
  train) flags=(--deterministic --prediction_map "$PREDICTION_MAP") ;;
  split_only) flags=(--verify_split_only) ;;
  *) echo 'RUN_MODE must be train or split_only' >&2; exit 2 ;;
esac
case "$PREDICTION_MAP" in
  none|test|full) ;;
  *) echo 'PREDICTION_MAP must be none, test or full' >&2; exit 2 ;;
esac
if [[ "$RUN_MODE" == train && ( "$GPU_IDS" == *,* || "$GPU_IDS" == -1 ) ]]; then
  echo 'Select exactly one GPU for comparable efficiency measurements.' >&2; exit 2
fi
[[ -f "$PYTHON_SCRIPT" ]] || { echo "Missing Python script: $PYTHON_SCRIPT" >&2; exit 2; }
[[ -d ./hsi_datasets ]] || { echo 'Missing ./hsi_datasets directory' >&2; exit 2; }

# Validate the fresh reports at the exact output path used by the supplied main.py.
# This is only a post-run check; it does not change any model or training operation.
verify_efficiency() {
  python - "$@" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

path, started, dataset, window, block, split, seed, epochs = sys.argv[1:]
path = Path(path)
json_path = path / 'efficiency_metrics.json'
csv_path = path / 'efficiency_metrics.csv'
summary_path = path / 'results_summary.json'

def require(condition, message):
    if not condition:
        raise SystemExit(f'[Efficiency check] FAILED: {message}')

for file in (json_path, csv_path, summary_path):
    require(file.is_file(), f'Missing {file}')
    require(file.stat().st_mtime_ns >= int(started), f'Stale report: {file}')
with json_path.open() as f:
    d = json.load(f)
with summary_path.open() as f:
    summary = json.load(f)
with csv_path.open(newline='') as f:
    rows = list(csv.DictReader(f))
require(len(rows) == 1, 'Expected exactly one efficiency CSV row')
expected = {'dataset': dataset, 'window_size': int(window), 'block_size': int(block),
            'split_seed': int(split), 'model_seed': int(seed), 'actual_epochs': int(epochs),
            'training_batch_size': 56, 'pca_bands': 15, 'test_batch_size': 32,
            'latency_batch_size': 1, 'latency_warmup_runs': 20, 'latency_timed_runs': 100,
            'visible_gpu_count': 1, 'latency_device': 'GPU:0', 'latency_status': 'ok',
            'model': 'FastKanMamba'}
for key, value in expected.items():
    require(d.get(key) == value, f'{key}: expected {value!r}, got {d.get(key)!r}')
    require(rows[0].get(key) == str(value), f'CSV mismatch: {key}')
for key in ('training_gpu_status', 'test_gpu_status', 'single_patch_gpu_status'):
    require(d.get(key) == 'ok', f'{key}: {d.get(key)}')
for key in ('parameters', 'graph_profiled_flops_per_patch', 'training_seconds',
            'test_prediction_seconds', 'training_gpu_peak_mib', 'test_gpu_peak_mib',
            'single_patch_gpu_peak_mib', 'inference_latency_mean_ms',
            'inference_latency_median_ms', 'inference_latency_p95_ms'):
    value = d.get(key)
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0, f'Invalid {key}: {value}')
require(bool(d.get('gpu_name')), 'Missing GPU model name')
samples = d.get('latency_samples_ms', [])
require(len(samples) == 100 and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in samples),
        'Missing or invalid latency samples')
for key in ('OA', 'AA', 'Kappa'):
    value = summary.get(key)
    require(isinstance(value, (int, float)) and math.isfinite(value), f'Invalid {key}: {value}')
print(f'[Efficiency check] PASS: {json_path}')
PY
}

mkdir -p logs
for dataset in "${datasets[@]}"; do
  for window_size in "${window_sizes[@]}"; do
    for block_size in "${block_sizes[@]}"; do
      for split_seed in "${seeds[@]}"; do
        model_seed="${MODEL_SEED:-$split_seed}"
        stamp="$(date +%Y%m%d_%H%M%S)"
        log="logs/${dataset}_disjoint_ws${window_size}_block${block_size}_split${split_seed}_model${model_seed}_${stamp}.log"
        run_started="$(python -c 'import time; print(time.time_ns())')"
        echo "Dataset=$dataset WS=$window_size block=$block_size split_seed=$split_seed model_seed=$model_seed GPU=$GPU_IDS run=$RUN_MODE Python=$PYTHON_SCRIPT"
        if PYTHONHASHSEED="$model_seed" CUDA_VISIBLE_DEVICES="$GPU_IDS" \
           python -u "$PYTHON_SCRIPT" \
             --dataset "$dataset" --window_size "$window_size" \
             --dl_method "$dl_method" --number_of_bands "$number_of_bands" \
             --batch_size "$batch_size" --epochs "$EPOCHS" \
             --seed "$model_seed" --split_seed "$split_seed" \
             --split_protocol disjoint --block_size "$block_size" \
             --train_ratio 0.50 --validation_ratio 0.50 --test_ratio 0.90 \
             --spatial_buffer 0 \
             "${flags[@]}" 2>&1 | tee "$log"; then
          if [[ "$RUN_MODE" == train ]]; then
            report_dir="KanMamba_8_chnal_32_bs_${batch_size}_blocksize_${block_size}_num_grid_8_baseupdate_False/${dataset}/${window_size}/arch_original/split_${split_seed}/seed_${model_seed}/FastKanMamba"
            verify_efficiency "$report_dir" "$run_started" "$dataset" "$window_size" "$block_size" "$split_seed" "$model_seed" "$EPOCHS" 2>&1 | tee -a "$log"
          fi
          echo "SUCCESS: WS=$window_size block=$block_size split_seed=$split_seed model_seed=$model_seed; log=$log"
        else
          rc=$?
          echo "FAILED (exit $rc): WS=$window_size block=$block_size split_seed=$split_seed model_seed=$model_seed; log=$log" >&2
          exit "$rc"
        fi
      done
    done
  done
done
echo 'Completed FKANMamba experiment.'








# #!/usr/bin/env bash
# # FKANMamba — original greedy-block disjoint protocol; sweep multiple block sizes.
# # No diagnostic/paper seed restrictions. Use SEEDS, MODEL_SEED, BLOCK_SIZES to override.
# set -Eeuo pipefail
# cd "$(dirname "${BASH_SOURCE[0]}")"

# export QT_QPA_PLATFORM=offscreen
# export MPLBACKEND=Agg
# export TF_FORCE_GPU_ALLOW_GROWTH=true
# export PYTHONUNBUFFERED=1

# PYTHON_SCRIPT="${PYTHON_SCRIPT:-main.py}"
# GPU_IDS="${GPU_IDS:-0}"
# EPOCHS="${EPOCHS:-50}"
# PREDICTION_MAP="${PREDICTION_MAP:-none}"  # test | validation | none
# RUN_MODE="${RUN_MODE:-train}"     # split_only | train

# datasets=(HC HH QUH TH PI)                     # PI QUH TH HH
# window_sizes=(12)
# block_sizes=(32)
# seeds=(42 123 2024 3407 777)                       # Spatial split seeds

# if [[ -n "${BLOCK_SIZES:-}" ]]; then read -r -a block_sizes <<< "$BLOCK_SIZES"; fi
# if [[ -n "${SEEDS:-}" ]]; then read -r -a seeds <<< "$SEEDS"; fi

# dl_method=PCA
# number_of_bands=15
# batch_size=56

# case "$RUN_MODE" in
#   train) flags=(--deterministic --prediction_map "$PREDICTION_MAP") ;;
#   split_only) flags=(--verify_split_only) ;;
#   *) echo 'RUN_MODE must be train or split_only' >&2; exit 2 ;;
# esac

# [[ -f "$PYTHON_SCRIPT" ]] || { echo "Missing Python script: $PYTHON_SCRIPT" >&2; exit 2; }
# [[ -d ./hsi_datasets ]] || { echo 'Missing ./hsi_datasets directory' >&2; exit 2; }

# mkdir -p logs
# for dataset in "${datasets[@]}"; do
#   for window_size in "${window_sizes[@]}"; do
#     for block_size in "${block_sizes[@]}"; do
#       for split_seed in "${seeds[@]}"; do
#         model_seed="${MODEL_SEED:-$split_seed}"
#         stamp="$(date +%Y%m%d_%H%M%S)"
#         log="logs/${dataset}_disjoint_ws${window_size}_block${block_size}_split${split_seed}_model${model_seed}_${stamp}.log"
#         echo "Dataset=$dataset WS=$window_size block=$block_size split_seed=$split_seed model_seed=$model_seed GPU=$GPU_IDS run=$RUN_MODE Python=$PYTHON_SCRIPT"
#         if PYTHONHASHSEED="$model_seed" CUDA_VISIBLE_DEVICES="$GPU_IDS" \
#            python -u "$PYTHON_SCRIPT" \
#              --dataset "$dataset" --window_size "$window_size" \
#              --dl_method "$dl_method" --number_of_bands "$number_of_bands" \
#              --batch_size "$batch_size" --epochs "$EPOCHS" \
#              --seed "$model_seed" --split_seed "$split_seed" \
#              --split_protocol disjoint --block_size "$block_size" \
#              --train_ratio 0.50 --validation_ratio 0.50 --test_ratio 0.90 \
#              --spatial_buffer 0 \
#              "${flags[@]}" 2>&1 | tee "$log"; then
#           echo "SUCCESS: WS=$window_size block=$block_size split_seed=$split_seed model_seed=$model_seed; log=$log"
#         else
#           rc=$?
#           echo "FAILED (exit $rc): WS=$window_size block=$block_size split_seed=$split_seed model_seed=$model_seed; log=$log" >&2
#           exit "$rc"
#         fi
#       done
#     done
#   done
# done
# echo 'Completed FKANMamba experiment.'





