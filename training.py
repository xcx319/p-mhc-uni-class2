"""
Training script for PmhcuniModel.

Supports both Stage-1 (single-allele) and Stage-2 (multi-allele) training.

Usage:
    # Stage-1 training
    python training.py config/default.yaml --output ./output

    # Stage-2 training (resume from Stage-1 checkpoint)
    python training.py config/stage2.yaml --output ./output --resume ./output/checkpoints/last.ckpt

    # Debug mode (single device, fast_dev_run)
    python training.py config/default.yaml --output ./output --debug
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
import copy
import yaml
import argparse

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

from pmhcuni.model import PmhcuniModel
from pmhcuni.data import PmhcuniDataset, Stage2DataModule
from pmhcuni.utils import load_allele_sequences


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train PmhcuniModel")
    parser.add_argument("config", type=str, help="Path to YAML config file.")
    parser.add_argument("--output", type=str, default="./output", help="Output dir.")
    parser.add_argument(
        "--allele_file", type=str, default=None,
        help="Path to allele pseudo-sequence file (CSV: allele,sequence).",
    )
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None, help="Resume from ckpt.")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_datamodule(data_cfg: dict, allele_sequences: dict):
    """
    Build the appropriate DataModule based on config.

    If both ``sa_path`` and ``ma_path`` are present, builds a Stage-2
    combined SA + MA DataModule. Otherwise, builds a Stage-1 SA-only
    DataModule.

    Args:
        data_cfg: Data configuration dict (from YAML config).
        allele_sequences: Ordered dict mapping allele name to pseudo-sequence.

    Returns:
        A PyTorch Lightning DataModule ready for training.
    """
    data_cfg = dict(data_cfg)
    data_cfg.pop("allele_sequences", None)

    sa_path = data_cfg.pop("sa_path", None)
    ma_path = data_cfg.pop("ma_path", None)

    if sa_path and ma_path:
        # Stage-2: combined SA + MA training
        # Remove Stage-1-only keys that Stage2DataModule does not accept
        data_cfg.pop("steps_per_epoch", None)
        # balance_sampling and pos_frac_target are forwarded to Stage2DataModule
        dataset = Stage2DataModule(
            sa_path=sa_path,
            ma_path=ma_path,
            allele_sequences=allele_sequences or {},
            **data_cfg,
        )
    else:
        # Stage-1 (or SA-only): use PmhcuniDataset
        # Remove stage-2-only keys that PmhcuniDataset doesn't accept
        data_cfg.pop("sa_repeat", None)
        data_cfg.pop("k_max", None)
        dataset = PmhcuniDataset(
            allele_sequences=allele_sequences or {},
            **data_cfg,
        )

    dataset.prepare_data()
    dataset.setup()
    return dataset


def build_model(model_cfg: dict, allele_sequences: dict, resume_path: str = None):
    """
    Build or load the PmhcuniModel.

    Args:
        model_cfg: Model configuration dict (from YAML config).
        allele_sequences: Ordered dict mapping allele name to pseudo-sequence.
        resume_path: Path to checkpoint for resuming training.

    Returns:
        A PmhcuniModel instance.
    """
    if resume_path:
        model = PmhcuniModel.load_from_checkpoint(
            resume_path,
            allele_sequences=allele_sequences,
            **model_cfg,
        )
    else:
        model = PmhcuniModel(
            allele_sequences=allele_sequences,
            **model_cfg,
        )
    return model


def build_trainer(trainer_cfg: dict, output_dir: str, debug: bool = False):
    """
    Build a PyTorch Lightning Trainer.

    Args:
        trainer_cfg: Trainer configuration dict (from YAML config).
        output_dir: Directory for checkpoints and logs.
        debug: If True, enable anomaly detection and fast_dev_run.

    Returns:
        A PyTorch Lightning Trainer instance.
    """
    trainer_cfg = copy.deepcopy(trainer_cfg)
    devices = trainer_cfg.get("devices", 1)

    if debug:
        torch.autograd.set_detect_anomaly(True)
        trainer_cfg.update(devices=1, fast_dev_run=True)

    if devices > 1:
        trainer_cfg["strategy"] = DDPStrategy(find_unused_parameters=False)

    # Checkpoint callback
    metric, mode = PmhcuniModel.selection_metric()
    checkpoint_cb = ModelCheckpoint(
        dirpath=os.path.join(output_dir, "checkpoints"),
        monitor=metric,
        mode=mode,
        save_top_k=1,
        save_last=True,
    )
    trainer_cfg.setdefault("callbacks", []).append(checkpoint_cb)
    trainer_cfg["default_root_dir"] = output_dir
    # BalancedBatchSampler handles DDP sharding internally; prevent Lightning from
    # wrapping the DataLoader with an extra DistributedSampler which would conflict
    # with the custom batch_sampler.
    trainer_cfg["use_distributed_sampler"] = False

    return pl.Trainer(**trainer_cfg)


def main():
    # Improve Tensor Core utilization for speed (recommended for Ampere+ GPUs)
    torch.set_float32_matmul_precision("medium")

    args = parse_args()

    # Load config
    config = load_config(args.config)
    os.makedirs(args.output, exist_ok=True)

    # Load allele sequences (CLI overrides config)
    data_cfg = config.get("data", {})
    allele_file = args.allele_file or data_cfg.get("allele_sequences")

    allele_sequences = None
    if allele_file:
        allele_sequences = load_allele_sequences(allele_file)

    # Build data, model, trainer
    dataset = build_datamodule(data_cfg, allele_sequences)
    model = build_model(
        config.get("model", {}), allele_sequences, args.resume
    )
    # torch.compile is applied inside PmhcuniModel.configure_model(),
    # which Lightning calls after DDP wrapping — see model.py.
    model._use_compile = not args.debug

    trainer = build_trainer(
        config.get("trainer", {}), args.output, args.debug
    )

    # Train
    trainer.fit(model, datamodule=dataset)


if __name__ == "__main__":
    main()
