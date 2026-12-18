# TRAINING

The training scripts are in [src/training](../src/training).

## Installing Dependencies

The training cluster did not support Docker or uv, so [requirements.txt](../src/training/requirements.txt) lists the dependencies for Linux. The versions are as close to the uv environment as possible, though reproducibility is lower. From the repository root, install them in a virtual environment.

```sh
pip install -r src/training/requirements.txt
```

[train_vae.py](../src/training/train_vae.py) and [train_rflow.py](../src/training/train_rflow.py) require Triton, which is unavailable in the Windows uv environment. [prepare_data.py](../src/training/prepare_data.py) and [encode_data.py](../src/training/encode_data.py) also run on Windows.

## Description of Scripts

### Image-flow training

Run the following steps in order from the repository root.

1. Prepare CT scans for training. [prepare_data.py](../src/training/prepare_data.py) converts NIfTI scans to `.pt` files.

```sh
python -m src.training.prepare_data
```

2. Train the VAE-GAN with [train_vae.py](../src/training/train_vae.py). This command requires at least four GPUs. The original run used four A100 GPUs with 40 GB each.

```sh
PYTHONPATH=$(pwd) torchrun --nproc_per_node=4 src/training/train_vae.py
```

3. Encode the CTs with [encode_data.py](../src/training/encode_data.py), which uses the mean of the trained VAE-GAN's conditional latent distribution. Use a GPU with 16 GB of VRAM.

```sh
python -m src.training.encode_data
```

4. Train the rectified-flow model with [train_rflow.py](../src/training/train_rflow.py). This command requires at least eight GPUs. The original run used eight A100 GPUs with 40 GB each.

```sh
PYTHONPATH=$(pwd) torchrun --nproc_per_node=8 src/training/train_rflow.py
```

**IMPORTANT**: Rectified-flow training runs without early stopping or validation loss and saves weights periodically. The final epoch's checkpoint was chosen manually for the original run.

### PCA training

Run the following steps in order from the repository root.

1. Prepare CT scans for training. [prepare_data.py](../src/training/prepare_data.py) converts NIfTI scans to `.pt` files.

```sh
python -m src.training.prepare_data
```

2. Calculate the atlas CT and the inter-patient and intra-patient DVFs with [prepare_dvfs.py](../src/training/prepare_dvfs.py). This runs on CPU and requires 256 GB of RAM.

```sh
python -m src.training.prepare_dvfs
```

3. Train the PCA model for CT generation incrementally with [train_pca.py](../src/training/train_pca.py). Use a machine with 256 GB of RAM. The original run used the CPU, and the script supports GPU acceleration for warping.

```sh
python -m src.training.train_pca
```

## Logging

The VAE and rectified-flow training scripts log metrics to Weights & Biases (W&B) so you can monitor training runs. Log in before starting either script.

```sh
wandb login
```

## Additional Notes

See the linked scripts for implementation details. Set the paths in [config.py](../src/training/helpers/config.py) to match the data location. Change other training parameters in the same file. The scripts take no command-line arguments.
