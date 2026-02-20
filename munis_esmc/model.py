"""
MunisESMCModel: Epitope-level prediction model using ESM C as backbone.

Replaces the original Munis model's ESM-2 backbone with ESM C (300M or 600M).
This is the no-flank variant — only peptide sequence features are used.

Architecture:
    Peptide tokens
        → ESM C Backbone (frozen or fine-tuned)
        → CLS token embedding (d_model)
        → Classification Head: Linear → ReLU → Linear → logit

Reference for ESM C model:
    https://github.com/evolutionaryscale/esm/blob/main/esm/models/esmc.py
"""

from __future__ import annotations

from typing import Optional
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytorch_lightning as pl

from esm.models.esmc import ESMC
from esm.tokenization import EsmSequenceTokenizer

from munis_esmc.metrics import GroupAveragePrecision


# ──────────────────────────────────────────────────────────────────
# ESM C backbone configurations
# ──────────────────────────────────────────────────────────────────
ESMC_CONFIGS = {
    "esmc_300m": {"d_model": 960, "n_heads": 15, "n_layers": 30},
    "esmc_600m": {"d_model": 1152, "n_heads": 18, "n_layers": 36},
}


class MunisESMCModel(pl.LightningModule):
    """
    Epitope eluted-ligand prediction model based on ESM C.

    No-flank mode: only uses the peptide sequence (no flanking regions).

    Args:
        esmc_model_name: Name of the pretrained ESM C model.
        hidden_dim: Hidden dimension for the classification head.
        lr: Learning rate for the classification head.
        lr_backbone: Learning rate for the ESM C backbone.
        weight_decay: Weight decay for the optimizer.
        freeze_backbone: Whether to freeze the ESM C backbone entirely.
        allele_sequences: Ordered dict mapping allele name → sequence (for metrics).
    """

    def __init__(
        self,
        esmc_model_name: str = "esmc_300m",
        hidden_dim: int = 256,
        lr: float = 1e-3,
        lr_backbone: float = 1e-5,
        weight_decay: float = 0.0,
        freeze_backbone: bool = False,
        allele_sequences: Optional[OrderedDict] = None,
        load_esm_from_checkpoint = False,
        esmc_checkpoint: str = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["allele_sequences"])

        self.lr = lr
        self.lr_backbone = lr_backbone
        self.weight_decay = weight_decay
        self.hidden_dim = hidden_dim
        self.esmc_model_name = esmc_model_name
        self.load_esm_from_checkpoint = load_esm_from_checkpoint
        self.esmc_checkpoint = esmc_checkpoint

        # ── Load pretrained ESM C backbone ──
        if self.load_esm_from_checkpoint:
            self.backbone: ESMC = ESMC.from_pretrained(
                esmc_model_name, device=torch.device("cpu"),
                from_pretrained=esmc_checkpoint, local_files_only=True)
        else:
            self.backbone: ESMC = ESMC.from_pretrained(
            esmc_model_name, device=torch.device("cpu"))

        # Remove the original sequence_head (language-model head) — we don't need it
        # We keep embed + transformer for feature extraction
        self.backbone.sequence_head = nn.Identity()  # type: ignore[assignment]

        # Resolve d_model from the config
        self.d_model = ESMC_CONFIGS[esmc_model_name]["d_model"]

        # Optionally freeze the backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # ── Classification head ──
        # Input: CLS token embedding of dimension d_model
        self.classifier = nn.Sequential(
            nn.Linear(self.d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # ── Metrics ──
        if allele_sequences is not None:
            group_map = OrderedDict(
                (i, k) for i, k in enumerate(allele_sequences.keys())
            )
        else:
            group_map = OrderedDict()
        self.el_avgp = GroupAveragePrecision(groups=group_map)

    @property
    def tokenizer(self) -> EsmSequenceTokenizer:
        return self.backbone.tokenizer

    # ──────────────────────────────────────────────
    # Feature extraction
    # ──────────────────────────────────────────────
    def extract_features(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
        """
        Run ESM C forward and extract the CLS token embedding.

        Args:
            sequence_tokens: (B, L) token IDs including BOS/EOS.

        Returns:
            cls_embedding: (B, d_model) embedding of the [CLS] token (position 0).
        """
        output = self.backbone(sequence_tokens=sequence_tokens)
        # output.embeddings has shape (B, L, d_model)
        # The CLS token is at position 0 (added by tokenizer)
        cls_embedding = output.embeddings[:, 0, :]  # (B, d_model)
        return cls_embedding

    # ──────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────
    def forward(
        self,
        sequence_tokens: torch.Tensor,
        return_feats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass.

        Args:
            sequence_tokens: (B, L) tokenized peptide sequences.
            return_feats: If True, also return the CLS features.

        Returns:
            logits: (B, 1)
            feats (optional): (B, d_model)
        """
        feats = self.extract_features(sequence_tokens)  # (B, d_model)
        logits = self.classifier(feats)  # (B, 1)

        if return_feats:
            return logits, feats
        return logits

    # ──────────────────────────────────────────────
    # Loss
    # ──────────────────────────────────────────────
    @staticmethod
    def compute_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits.view(-1), labels.view(-1)
        )

    # ──────────────────────────────────────────────
    # Training / Validation steps
    # ──────────────────────────────────────────────
    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self.forward(batch["sequence_tokens"])
        loss = self.compute_loss(logits, batch["label"])
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        logits = self(batch["sequence_tokens"])
        loss = self.compute_loss(logits, batch["label"])
        self.log("val/loss", loss, prog_bar=True)

        preds = torch.sigmoid(logits[:, 0])
        self.el_avgp(preds, batch["label"].long(), batch["groups"])

    def on_validation_epoch_end(self) -> None:
        try:
            el_avgp = self.el_avgp.compute()
            avg_el_avgp = float(np.mean(list(el_avgp.values())))
        except Exception:
            avg_el_avgp = -1.0
        self.log("val/el_avgp", avg_el_avgp, prog_bar=True)
        self.el_avgp.reset()

    # ──────────────────────────────────────────────
    # Optimizer with differential learning rates
    # ──────────────────────────────────────────────
    def configure_optimizers(self):
        backbone_params = [
            p for k, p in self.named_parameters()
            if p.requires_grad and "backbone" in k
        ]
        head_params = [
            p for k, p in self.named_parameters()
            if p.requires_grad and "backbone" not in k
        ]

        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": self.lr_backbone})
        if head_params:
            param_groups.append({"params": head_params, "lr": self.lr})

        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        return optimizer

    # ──────────────────────────────────────────────
    # Convenience class methods
    # ──────────────────────────────────────────────
    @classmethod
    def selection_metric(cls) -> tuple[str, str]:
        return "val/el_avgp", "max"


class EnsembleMunisESMCModel(nn.Module):
    """
    Ensemble wrapper: loads multiple MunisESMCModel checkpoints and
    averages their predictions.
    """

    def __init__(self, checkpoints: list[str]):
        super().__init__()
        models = []
        for ckpt in checkpoints:
            model = MunisESMCModel.load_from_checkpoint(ckpt, map_location="cpu")
            model.eval()
            models.append(model)
        self.models = nn.ModuleList(models)
        self.d_model = models[0].d_model

    @torch.no_grad()
    def forward(
        self,
        sequence_tokens: torch.Tensor,
        return_feats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        all_logits = []
        all_feats = []

        for model in self.models:
            logits, feats = model(sequence_tokens, return_feats=True)
            all_logits.append(logits)
            all_feats.append(feats)

        # (n_models, B, 1)
        stacked_logits = torch.stack(all_logits, dim=0)

        if return_feats:
            stacked_feats = torch.stack(all_feats, dim=0)
            return stacked_logits, stacked_feats
        return stacked_logits
