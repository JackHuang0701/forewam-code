#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Reference run: 2 nodes x 8 GPUs, FP32, global batch 16 x 4 x 2 = 128.
: "${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node address}"
: "${NODE_RANK:?Set NODE_RANK to 0 or 1}"
: "${RUN_DIR:?Set the same RUN_DIR on both nodes}"
[[ "${NODE_RANK}" == 0 || "${NODE_RANK}" == 1 ]] || {
  echo 'NODE_RANK must be 0 or 1' >&2; exit 2;
}
export FASTWAM_EXPECTED_WORLD_SIZE=16
export FASTWAM_EXPECTED_GLOBAL_BATCH_SIZE=128
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$PWD/checkpoints}"

exec accelerate launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_machines 2 --num_processes 16 \
  --machine_rank "${NODE_RANK}" \
  --main_process_ip "${MASTER_ADDR}" \
  --main_process_port "${MASTER_PORT:-29500}" \
  scripts/train.py --config-name forewam \
  "output_dir=${RUN_DIR}" "$@"
