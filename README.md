# MLOPS Project 2: Containerization

This repository contains the code and resources for the project 2 of the MLOPS course at HSLU.
The goal of this project is to convert an existing machine learning project into a containerized application using Docker.

The project is based on a Jupyter notebook provided as part of the course material.
The notebook performs finetuning of pretrained transformer models for paraphrase detection using the `transformers` library from Hugging Face.

## Project Structure

The project is organized into the following main directories:

- `legacy/`: Contains the Jupyter notebook with the original code before containerization.
- `scripts/`: Contains shell scripts to run the training with the best-known configuration found in Project 1 and the Python training script. The shell scripts call the Python script with the appropriate arguments.
- `src/`: Contains the source code for the ML model and data loading.

## Run Locally

First, clone the repository:

```bash
# with HTTPS
git clone https://github.com/Davee02/HSLU.MLOPS.Containerization
# or with SSH
git clone git@github.com:Davee02/HSLU.MLOPS.Containerization.git
```

Then you can choose between two options to run the project locally: using Docker or using Python directly.

### Option 1: Using Docker

1. Make sure you have Docker installed on your machine. Refer to [Docker's official installation guide](https://docs.docker.com/engine/install/) if you haven't installed it yet.

2. (If you don't want to use experiment tracking with Weights & Biases, you can skip this step) Navigate to <https://wandb.ai/authorize> to get your W&B API key. Set it as an environment variable in your current terminal session:

```bash
# If using bash:
export WANDB_API_KEY=<your_api_key>

# If using powershell:
$env:WANDB_API_KEY="<your_api_key>"

# If using cmd:
set WANDB_API_KEY=<your_api_key>
```

3. Adjust the W&B configuration in the `scripts/train-best-configuration-docker` script if necessary (project, entity and experiment name). If you want to disable W&B logging entirely, you can add the `--no_wandb` flag to the script.

4. Build the Docker image using Docker Compose:

```bash
docker compose build
```

5. Start the Docker image using Docker Compose:

```bash
docker compose up
```

The training process will start automatically inside the Docker container.
You can monitor the training progress in the terminal or on your Weights & Biases dashboard if you have enabled W&B logging.

Because GPU support is disabled in this setup, all training will be performed on the CPU.
For the default configuration, you can expect the training to take around 20 minutes on a 8-core CPU machine.

### Option 2: Using Python Directly

1. Make sure you have installed `uv` on your machine. Refer to [uv's official installation guide](https://docs.astral.sh/uv/getting-started/installation/) if you haven't installed it yet.

2. Install the required dependencies:

```bash
# if you want CUDA support in your training:
uv sync --extra cu128

# if you want CPU-only training:
uv sync --extra cpu
```

3. Activate the virtual environment created by `uv`:

```bash
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows
```

You've now successfully set up the project locally.
You can now make changes to the codebase and run the training script directly using Python:

```bash
python scripts/train.py # ... your arguments here
```

Or you can run the provided training script with the best-known configuration:

```bash
bash scripts/train-best-configuration.sh
```

This training script is configured to use Weights & Biases for experiment tracking by default.
If you don't want to use W&B, you can disable it by adding the `--no_wandb` flag to the script.

As long as you didn't disable checkpoint saving in the script (using `--skip_checkpoints`), the trained model checkpoints will be saved in the `checkpoints/wandb/` directory.

## Available Parameters

The training script (`train.py`) accepts the following CLI arguments:

- `--model_name_or_path`: Pretrained model name or path (default: `distilbert-base-uncased`)
- `--lr`, `--learning_rate`: Learning rate (default: `2e-5`)
- `--weight_decay`: Weight decay for optimizer (default: `0.0`)
- `--warmup_steps`: Proportion of total steps for warmup, 0.0 to 1.0 (default: `0.0`)
- `--adam_beta_1`: Adam beta 1 parameter (default: `0.9`)
- `--adam_beta_2`: Adam beta 2 parameter (default: `0.999`)
- `--adam_epsilon`: Adam epsilon parameter (default: `1e-08`)
- `--epochs`: Number of training epochs (default: `3`)
- `--train_batch_size`: Training batch size (default: `32`)
- `--eval_batch_size`: Evaluation batch size (default: `32`)
- `--max_seq_length`: Maximum sequence length (default: `128`)
- `--accumulate_grad_batches`: Number of batches to accumulate gradients (default: `1`)
- `--skip_checkpoints`: Skip saving checkpoints (flag, also reads from `SKIP_CHECKPOINTS` env var)
- `--checkpoint_dir`: Directory to save model checkpoints (default: `checkpoints/`)
- `--wandb_project`: Wandb project name (default: `glue-training`)
- `--wandb_entity`: Wandb entity (username or team name) (default: `None`)
- `--wandb_experiment_name`: Name for this experiment run (also reads from `WANDB_EXPERIMENT_NAME` env var). If not provided, a default name containing the hyperparameter values will be generated.
- `--no_wandb`: Disable Wandb logging (flag)
- `--seed`: Random seed for reproducibility (default: `42`)
- `--accelerator`: Accelerator type (choices: `auto`, `cpu`, `gpu`, `tpu`, default: `auto`)
- `--devices`: Number of accelerators to use (default: `1`)
