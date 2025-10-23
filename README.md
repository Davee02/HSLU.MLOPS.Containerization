Run with best hyperparameter configuration found in project 1:

```bash	
uv run scripts/train.py \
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
    --wandb_project project2-task1-getting-it-to-run \
    --wandb_entity dhodel-hslu-mlops-hs25 \
    --seed 42 \
    --accelerator auto \
    --devices 1 \
    --precision 32
```

Get API key from: https://wandb.ai/authorize and set it up with:

```bash
export WANDB_API_KEY=<key>
docker compose up
```