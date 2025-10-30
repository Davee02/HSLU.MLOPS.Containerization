import argparse
import os
import sys
from pathlib import Path

# Add src directory to Python path
project_root = Path(__file__).parent.parent
src_dir = project_root / "src"
sys.path.insert(0, str(src_dir))

import lightning as L
import wandb
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from data import GLUEDataModule
from model import GLUETransformer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a transformer model on GLUE tasks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model arguments
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="distilbert-base-uncased",
        help="Pretrained model name or path",
    )

    # Training arguments
    parser.add_argument(
        "--lr",
        "--learning_rate",
        type=float,
        default=2e-5,
        dest="learning_rate",
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for optimizer",
    )
    parser.add_argument(
        "--warmup_steps",
        type=float,
        default=0.0,
        help="Proportion of total steps for warmup (0.0 to 1.0)",
    )
    parser.add_argument(
        "--adam_beta_1",
        type=float,
        default=0.9,
        help="Adam beta 1 parameter",
    )
    parser.add_argument(
        "--adam_beta_2",
        type=float,
        default=0.999,
        help="Adam beta 2 parameter",
    )
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-08,
        help="Adam epsilon parameter",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=32,
        help="Training batch size",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
        help="Evaluation batch size",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=128,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="Number of batches to accumulate gradients",
    )

    # Checkpoint and logging arguments
    parser.add_argument(
        "--skip_checkpoints",
        action="store_true",
        help="Skip saving checkpoints",
    )

    skip_checkpoints_env = os.environ.get("SKIP_CHECKPOINTS", None)
    if skip_checkpoints_env is not None:
        print(f"Using skip_checkpoints from environment: {skip_checkpoints_env}")

    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="glue-training",
        help="Wandb project name",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="Wandb entity (username or team name)",
    )

    parser.add_argument(
        "--wandb_experiment_name",
        type=str,
        help="Name for this experiment run",
    )

    wandb_experiment_name = os.environ.get("WANDB_EXPERIMENT_NAME", None)
    if wandb_experiment_name is not None:
        print(f"Using Wandb experiment name from environment: {wandb_experiment_name}")

    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable Wandb logging",
    )

    # System arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        choices=["auto", "cpu", "gpu", "tpu"],
        help="Accelerator type",
    )
    parser.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Number of devices to use",
    )

    args = parser.parse_args()

    args.wandb_experiment_name = (
        wandb_experiment_name
        if wandb_experiment_name is not None
        else args.wandb_experiment_name
    )
    args.skip_checkpoints = (
        skip_checkpoints_env.lower() == "true"
        if skip_checkpoints_env is not None
        else args.skip_checkpoints
    )

    return args


def main():
    args = parse_args()

    L.seed_everything(args.seed)

    # Create checkpoint directory
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Initialize data module
    task_name = "mrpc"
    print(f"Loading data for task: {task_name}")
    dm = GLUEDataModule(
        model_name_or_path=args.model_name_or_path,
        task_name=task_name,
        max_seq_length=args.max_seq_length,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
    )
    dm.setup("fit")

    # Generate experiment name if not provided
    if args.wandb_experiment_name is None:
        args.wandb_experiment_name = (
            f"{task_name}-lr_{args.learning_rate:.2e}-"
            f"weight_decay_{args.weight_decay}-warmup_steps_{args.warmup_steps}-accumulate_grad_batches_{args.accumulate_grad_batches}-adam_beta_1_{args.adam_beta_1}-adam_beta_2_{args.adam_beta_2}-adam_epsilon_{args.adam_epsilon}-seed_{args.seed}"
        )

    # Initialize logger
    if not args.no_wandb:
        wandb.login(verify=True)

        print(f"Initializing Wandb logger: {args.wandb_project}/{args.wandb_experiment_name}")
        logger = WandbLogger(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_experiment_name,
            save_dir=str(checkpoint_dir),
        )
    else:
        logger = None
        print("Wandb logging disabled")

    print(f"Initializing model: {args.model_name_or_path}")
    model = GLUETransformer(
        model_name_or_path=args.model_name_or_path,
        num_labels=dm.num_labels,
        eval_splits=dm.eval_splits,
        task_name=dm.task_name,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        adam_beta_1=args.adam_beta_1,
        adam_beta_2=args.adam_beta_2,
        adam_epsilon=args.adam_epsilon,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=checkpoint_dir / args.wandb_experiment_name,
            filename="best-{epoch:02d}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        )
    ]

    if args.skip_checkpoints:
        print("Skipping model checkpointing as per user request")
        callbacks = []

    # Initialize trainer
    print(f"Training for {args.epochs} epochs on {args.accelerator}")
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        logger=logger,
        callbacks=callbacks,
        accumulate_grad_batches=args.accumulate_grad_batches,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    print("Starting training...")
    trainer.fit(model, datamodule=dm)

    print("\n" + "=" * 50)
    print("Training completed!")
    print("=" * 50)

    if not args.no_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()