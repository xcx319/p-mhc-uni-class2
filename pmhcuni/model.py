"""
PmhcuniModel: Epitope-level prediction model using ESM C as backbone.

Replaces the original model's ESM-2 backbone with ESM C (300M or 600M).
This is the no-flank variant — only peptide sequence features are used.

Architecture:
    Peptide tokens
        → ESM C Backbone (frozen or fine-tuned)
        → CLS embedding (d_model) concatenated with mask-mean pooled embedding (d_model)
        → Classification Head: LayerNorm → Linear → GELU → Dropout → Linear → logit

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

from pmhcuni.metrics import GroupAveragePrecision


# ──────────────────────────────────────────────────────────────────
# ESM C backbone configurations
# ──────────────────────────────────────────────────────────────────
ESMC_CONFIGS = {
    "esmc_300m": {"d_model": 960, "n_heads": 15, "n_layers": 30},
    "esmc_600m": {"d_model": 1152, "n_heads": 18, "n_layers": 36},
}


class PmhcuniModel(pl.LightningModule):
    """
    Epitope eluted-ligand prediction model based on ESM C.

    No-flank mode: only uses the peptide sequence (no flanking regions).

    Args:
        esmc_model_name: Name of the pretrained ESM C model.
        hidden_dim: Hidden dimension for the classification head.
        lr: Learning rate for the classification head.
        lr_backbone: Learning rate for the top ESM C backbone layers.
        weight_decay: Weight decay for the optimizer.
        freeze_backbone: Whether to freeze the ESM C backbone entirely.
        allele_sequences: Ordered dict mapping allele name → sequence (for metrics).
        pos_weight: Positive-class weight for weighted BCE loss.  When None,
            a default is computed from ``pos_frac`` / ``pos_neg_ratio`` if
            provided; otherwise the loss is unweighted.
        pos_frac: Fraction of positives in the training set (used to derive
            ``pos_weight`` automatically when ``pos_weight`` is None).
        pos_neg_ratio: pos/neg ratio (alternative to ``pos_frac``).
        dropout: Dropout probability in the classification head.
        llrd: Layer-wise learning-rate decay factor for the backbone.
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
        pos_weight: Optional[float] = None,
        pos_frac: Optional[float] = None,
        pos_neg_ratio: Optional[float] = None,
        dropout: float = 0.1,
        llrd: float = 0.9,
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
        self.dropout = dropout
        self.llrd = llrd

        # ── Resolve pos_weight ──
        # Priority: explicit pos_weight > derived from pos_frac > derived from pos_neg_ratio
        if pos_weight is not None:
            self._pos_weight_value: Optional[float] = float(pos_weight)
        elif pos_frac is not None and 0.0 < pos_frac < 1.0:
            self._pos_weight_value = (1.0 - pos_frac) / pos_frac
        elif pos_neg_ratio is not None and pos_neg_ratio > 0.0:
            self._pos_weight_value = 1.0 / pos_neg_ratio
        else:
            self._pos_weight_value = None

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
        # Input: CLS embedding (d_model) concatenated with mean embedding (d_model) → 2 * d_model
        in_dim = 2 * self.d_model
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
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
        Run ESM C forward and extract a combined CLS + mask-mean pooled embedding.

        The mask used for mean-pooling excludes:
          - Position 0 (CLS/BOS token)
          - EOS token positions
          - PAD token positions

        Args:
            sequence_tokens: (B, L) token IDs including BOS/EOS.

        Returns:
            feats: (B, 2 * d_model) concatenation of CLS and mean embeddings.
        """
        output = self.backbone(sequence_tokens=sequence_tokens)
        # output.embeddings has shape (B, L, d_model)
        embeddings = output.embeddings  # (B, L, d_model)

        # CLS embedding is always at position 0
        cls_embedding = embeddings[:, 0, :]  # (B, d_model)

        # Build mask for mean-pooling: include only regular (non-special) tokens.
        # Identify special token ids from the tokenizer.
        tokenizer = self.tokenizer
        pad_id = tokenizer.pad_token_id  # padding token
        eos_id = tokenizer.eos_token_id  # end-of-sequence token

        # True → include in mean; exclude PAD and EOS
        mask = (sequence_tokens != pad_id) & (sequence_tokens != eos_id)
        mask[:, 0] = False  # always exclude position 0 (CLS/BOS)

        # Mean over included positions; fall back to CLS if all positions masked
        mask_f = mask.unsqueeze(-1).float()          # (B, L, 1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)    # (B, 1)
        mean_embedding = (embeddings * mask_f).sum(dim=1) / denom  # (B, d_model)

        feats = torch.cat([cls_embedding, mean_embedding], dim=-1)  # (B, 2 * d_model)
        return feats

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
            return_feats: If True, also return the concatenated CLS+mean features.

        Returns:
            logits: (B, 1)
            feats (optional): (B, 2 * d_model)
        """
        feats = self.extract_features(sequence_tokens)  # (B, 2 * d_model)
        logits = self.classifier(feats)  # (B, 1)

        if return_feats:
            return logits, feats
        return logits

    # ──────────────────────────────────────────────
    # Loss
    # ──────────────────────────────────────────────
    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Weighted binary cross-entropy loss.

        Uses ``self._pos_weight_value`` when set, placing that scalar as the
        ``pos_weight`` tensor (on the same device/dtype as *logits*).
        Falls back to unweighted BCE when no pos_weight is configured.
        """
        pos_weight_tensor: Optional[torch.Tensor] = None
        if self._pos_weight_value is not None:
            pos_weight_tensor = torch.tensor(
                [self._pos_weight_value],
                device=logits.device,
                dtype=logits.dtype,
            )
        return F.binary_cross_entropy_with_logits(
            logits.view(-1), labels.view(-1), pos_weight=pos_weight_tensor
        )

    # ──────────────────────────────────────────────
    # Training / Validation steps
    # ──────────────────────────────────────────────
    def _mil_loss(self, batch: dict) -> torch.Tensor:
        """
        Winner-takes-all MIL loss for stage-2 combined SA + MA batches.

        For SA samples (is_sa=True):  use the single candidate logit directly.
        For MA samples (is_sa=False): apply bag_mask, select winner via argmax,
                                      compute BCE on the winner logit vs label.

        Args:
            batch: dict with keys
                ``sequence_tokens`` (B, K_max, L),
                ``bag_mask``        (B, K_max),
                ``label``           (B,),
                ``is_sa``           (B,).

        Returns:
            Scalar loss tensor.
        """
        seq_tokens = batch["sequence_tokens"]   # (B, K_max, L)
        bag_mask   = batch["bag_mask"]          # (B, K_max)
        labels     = batch["label"]             # (B,)
        is_sa      = batch["is_sa"]             # (B,)

        B, K_max, L = seq_tokens.shape

        # ── Forward pass: reshape to (B*K_max, L), then back to (B, K_max) ──
        logits_flat = self.forward(seq_tokens.view(B * K_max, L))   # (B*K_max, 1)
        logits = logits_flat.view(B, K_max)                         # (B, K_max)

        # ── Mask invalid candidates with -inf ──
        logits_masked = logits.clone()
        logits_masked[~bag_mask] = float("-inf")

        # ── Gather per-sample logits ──
        all_logits: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        # SA: use candidate index 0
        if is_sa.any():
            all_logits.append(logits[is_sa, 0])
            all_labels.append(labels[is_sa])

        # MA: winner-takes-all (argmax over masked logits)
        ma_mask = ~is_sa
        if ma_mask.any():
            ma_logits = logits_masked[ma_mask]                          # (n_ma, K_max)
            winner_idx = ma_logits.argmax(dim=1)                        # (n_ma,)
            winner_logits = ma_logits.gather(
                1, winner_idx.unsqueeze(1)
            ).squeeze(1)                                                 # (n_ma,)
            all_logits.append(winner_logits)
            all_labels.append(labels[ma_mask])

        combined_logits = torch.cat(all_logits)
        combined_labels = torch.cat(all_labels)
        return self.compute_loss(combined_logits, combined_labels)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        if "bag_mask" in batch:
            # Stage-2: MIL winner-takes-all for MA; direct BCE for SA
            loss = self._mil_loss(batch)
        else:
            # Stage-1: standard SA training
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
    # Optimizer with LLRD (layer-wise LR decay)
    # ──────────────────────────────────────────────
    def configure_optimizers(self):
        """
        Build AdamW optimizer with layer-wise learning-rate decay (LLRD).

        Parameter groups (highest → lowest lr):
          1. Classification head  → ``lr``
          2. Backbone transformer layers (top → bottom) → ``lr_backbone * llrd^k``
             where k=0 for the topmost layer, increasing downward.
          3. Backbone embedding layer → ``lr_backbone * llrd^n_layers``

        If the transformer block list cannot be found, falls back to two groups:
        backbone (``lr_backbone``) and head (``lr``).
        """
        param_groups: list[dict] = []

        # ── Head parameters ──
        head_params = [
            p for k, p in self.named_parameters()
            if p.requires_grad and "backbone" not in k
        ]
        if head_params:
            param_groups.append({"params": head_params, "lr": self.lr})

        # ── Backbone LLRD ──
        # Try to locate the list of transformer blocks for per-layer decay.
        transformer_blocks = None
        if (
            hasattr(self.backbone, "transformer")
            and hasattr(self.backbone.transformer, "blocks")
        ):
            transformer_blocks = list(self.backbone.transformer.blocks)

        if transformer_blocks is not None:
            assigned_ids: set[int] = set()

            # Iterate layers from top (last) to bottom (first); k=0 → lr_backbone
            for k, layer in enumerate(reversed(transformer_blocks)):
                layer_lr = self.lr_backbone * (self.llrd ** k)
                layer_params = [p for p in layer.parameters() if p.requires_grad]
                if layer_params:
                    param_groups.append({"params": layer_params, "lr": layer_lr})
                for p in layer.parameters():
                    assigned_ids.add(id(p))

            # Remaining backbone params (embed layer, final norm, etc.) get smallest lr
            embed_lr = self.lr_backbone * (self.llrd ** len(transformer_blocks))
            remaining = [
                p for p in self.backbone.parameters()
                if p.requires_grad and id(p) not in assigned_ids
            ]
            if remaining:
                param_groups.append({"params": remaining, "lr": embed_lr})
        else:
            # Fallback: single backbone group (no LLRD)
            backbone_params = [
                p for k, p in self.named_parameters()
                if p.requires_grad and "backbone" in k
            ]
            if backbone_params:
                param_groups.append({"params": backbone_params, "lr": self.lr_backbone})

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


class EnsemblePmhcuniModel(nn.Module):
    """
    Ensemble wrapper: loads multiple PmhcuniModel checkpoints and
    averages their predictions.
    """

    def __init__(self, checkpoints: list[str]):
        super().__init__()
        models = []
        for ckpt in checkpoints:
            model = PmhcuniModel.load_from_checkpoint(ckpt, map_location="cpu")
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
