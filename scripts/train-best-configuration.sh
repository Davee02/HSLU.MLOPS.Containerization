#!/bin/bash

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

uv run "$SCRIPT_DIR/train.py" \
    --model_name_or_path distilbert-base-uncased \
    --lr 2e-5 \
    --weight_decay 0.0 \
    --warmup_steps 0.15 \
    --adam_beta_1 0.95 \
    --adam_beta_2 0.999 \
    --adam_epsilon 1e-8 \
    --epochs 3 \
    --train_batch_size 32 \
    --eval_batch_size 32 \
    --max_seq_length 128 \
    --accumulate_grad_batches 1 \
    --checkpoint_dir checkpoints/ \
    --wandb_project project2-containerization \
    --wandb_entity dhodel-hslu-mlops-hs25 \
    --wandb_experiment_name local-machine-best-configuration \
    --seed 42 \
    --accelerator auto \
    --devices 1 \
    --precision 32