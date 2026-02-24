"""
Training script for PmhcuniModel.

Usage:
    python train.py config/default.yaml --output ./output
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


def main():
    # Improve Tensor Core utilization for speed (recommended for Ampere+ GPUs)
    torch.set_float32_matmul_precision("medium")

    parser = argparse.ArgumentParser(description="Train PmhcuniModel")
    parser.add_argument("config", type=str, help="Path to YAML config file.")
    parser.add_argument("--output", type=str, default="./output", help="Output dir.")
    parser.add_argument(
        "--allele_file", type=str, default=None,
        help="Path to allele pseudo-sequence file (TSV: allele<TAB>sequence).",
    )
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None, help="Resume from ckpt.")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    os.makedirs(args.output, exist_ok=True)

    # Load allele sequences (CLI overrides config)
    data_cfg = config.get("data", {})
    allele_file = args.allele_file or data_cfg.get("allele_sequences")

    allele_sequences = None
    if allele_file:
        allele_sequences = load_allele_sequences(allele_file)

    # ── Data ──
    # Avoid passing allele_sequences twice (explicit arg + config dict)
    data_cfg = dict(data_cfg)
    data_cfg.pop("allele_sequences", None)

    # Detect stage: if both sa_path and ma_path are present → stage-2
    sa_path = data_cfg.pop("sa_path", None)
    ma_path = data_cfg.pop("ma_path", None)

    if sa_path and ma_path:
        # Stage-2: combined SA + MA training
        # Remove Stage-1-only balance sampling keys
        data_cfg.pop("balance_sampling", None)
        data_cfg.pop("pos_frac_target", None)
        data_cfg.pop("steps_per_epoch", None)
        dataset = Stage2DataModule(
            sa_path=sa_path,
            ma_path=ma_path,
            allele_sequences=allele_sequences or {},
            **data_cfg,
        )
    else:
        # Stage-1 (or SA-only): use existing PmhcuniDataset
        # Remove stage-2-only keys that PmhcuniDataset doesn't accept
        data_cfg.pop("sa_repeat", None)
        data_cfg.pop("k_max", None)
        dataset = PmhcuniDataset(
            allele_sequences=allele_sequences or {},
            **data_cfg,
        )
    dataset.prepare_data()
    dataset.setup()

    # ── Model ──
    model_cfg = config.get("model", {})
    model = PmhcuniModel(
        allele_sequences=allele_sequences,
        **model_cfg,
    )

    if args.resume:
        model = PmhcuniModel.load_from_checkpoint(
            args.resume,
            allele_sequences=allele_sequences,
            **model_cfg,
        )

    # ── Trainer ──
    trainer_cfg = copy.deepcopy(config.get("trainer", {}))
    devices = trainer_cfg.get("devices", 1)

    if args.debug:
        torch.autograd.set_detect_anomaly(True)
        trainer_cfg.update(devices=1, fast_dev_run=True)
        data_cfg["num_workers"] = 0

    if devices > 1:
        trainer_cfg["strategy"] = DDPStrategy(find_unused_parameters=False)

    # Checkpoint callback
    metric, mode = PmhcuniModel.selection_metric()
    checkpoint_cb = ModelCheckpoint(
        dirpath=os.path.join(args.output, "checkpoints"),
        monitor=metric,
        mode=mode,
        save_top_k=1,
        save_last=True,
    )
    trainer_cfg.setdefault("callbacks", []).append(checkpoint_cb)
    trainer_cfg["default_root_dir"] = args.output

    trainer = pl.Trainer(**trainer_cfg)
    trainer.fit(model, datamodule=dataset)


if __name__ == "__main__":
    main()