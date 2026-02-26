"""
PmhcuniModel: Epitope-level prediction model using ESM C as backbone.

Replaces the original model's ESM-2 backbone with ESM C (300M or 600M).
This is the no-flank variant — only peptide sequence features are used.

Architecture:
    Peptide tokens
        → ESM C Backbone (frozen or fine-tuned)
        → Pooling (mean / attention / concat of mean+max+attn)
        → CLS embedding concatenated with pooled embedding
        → EL head (BCEWithLogits) and/or BA head (MSE/Huber regression)

Pooling modes (``pooling_mode``):
    "mean"   — CLS + mask-mean (2 × d_model, default / backward-compat)
    "attn"   — CLS + attention-weighted (2 × d_model)
    "concat" — CLS + mean + max + attn (4 × d_model)

Multi-task learning (``use_ba_head=True``):
    Adds a Binding Affinity regression head sharing the same backbone.
    EL and BA tasks can be present simultaneously in a batch; each loss is
    computed only when the corresponding label key is present.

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

# Valid pooling modes
_POOLING_MODES = ("mean", "attn", "concat")


# ──────────────────────────────────────────────────────────────────
# Attention Pooling module
# ──────────────────────────────────────────────────────────────────
class AttentionPooling(nn.Module):
    """
    Learnable attention-weighted pooling over sequence positions.

    A single linear projection maps each token embedding to a scalar score.
    Scores are masked (PAD/EOS/BOS excluded), normalised with softmax, then
    used to compute a weighted sum of the embeddings.

    Args:
        d_model: Embedding dimension.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(d_model, 1, bias=False)

    def forward(
        self,
        embeddings: torch.Tensor,  # (B, L, d_model)
        mask: torch.Tensor,        # (B, L) bool, True = include
    ) -> torch.Tensor:             # (B, d_model)
        """
        Args:
            embeddings: Token embeddings of shape (B, L, d_model).
            mask: Boolean mask of shape (B, L); True = valid position.

        Returns:
            Attention-pooled tensor of shape (B, d_model).
        """
        scores = self.attn_proj(embeddings).squeeze(-1)       # (B, L)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)                # (B, L)
        # Replace NaN arising from all-masked rows with 0 (fall back to zero vec)
        weights = torch.nan_to_num(weights, nan=0.0)
        return (embeddings * weights.unsqueeze(-1)).sum(dim=1)  # (B, d_model)


class PmhcuniModel(pl.LightningModule):
    """
    Epitope eluted-ligand (EL) prediction model based on ESM C, with optional
    Binding Affinity (BA) regression head for multi-task learning.

    No-flank mode: only uses the peptide sequence (no flanking regions).

    Args:
        esmc_model_name: Name of the pretrained ESM C model.
        hidden_dim: Hidden dimension for the classification/regression heads.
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
        pooling_mode: Pooling strategy for sequence embeddings.
            ``"mean"`` – CLS + mask-mean (2 × d_model, backward-compatible default).
            ``"attn"`` – CLS + attention-weighted pool (2 × d_model).
            ``"concat"`` – CLS + mean + max + attn concatenated (4 × d_model).
        use_ba_head: Whether to add a Binding Affinity regression head.
        loss_weight_el: Scalar weight applied to the EL loss.
        loss_weight_ba: Scalar weight applied to the BA loss.
        ba_loss: Loss function for BA regression; ``"mse"`` or ``"huber"``.
        ba_label_transform: Optional transform applied to BA labels before loss.
            ``"none"`` – identity (use raw label values).
            ``"log"`` – natural log of the label.
            ``"neg_log50k"`` – ``-log(label / 50000)`` (common IC50 transform).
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
        load_esm_from_checkpoint=False,
        esmc_checkpoint: Optional[str] = None,
        pos_weight: Optional[float] = None,
        pos_frac: Optional[float] = None,
        pos_neg_ratio: Optional[float] = None,
        dropout: float = 0.1,
        llrd: float = 0.9,
        pooling_mode: str = "mean",
        use_ba_head: bool = False,
        loss_weight_el: float = 1.0,
        loss_weight_ba: float = 1.0,
        ba_loss: str = "mse",
        ba_label_transform: str = "none",
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["allele_sequences"])

        if pooling_mode not in _POOLING_MODES:
            raise ValueError(
                f"pooling_mode must be one of {_POOLING_MODES}, got {pooling_mode!r}"
            )

        self.lr = lr
        self.lr_backbone = lr_backbone
        self.weight_decay = weight_decay
        self.hidden_dim = hidden_dim
        self.esmc_model_name = esmc_model_name
        self.load_esm_from_checkpoint = load_esm_from_checkpoint
        self.esmc_checkpoint = esmc_checkpoint
        self.dropout = dropout
        self.llrd = llrd
        self.pooling_mode = pooling_mode
        self.use_ba_head = use_ba_head
        self.loss_weight_el = loss_weight_el
        self.loss_weight_ba = loss_weight_ba
        self.ba_loss = ba_loss
        self.ba_label_transform = ba_label_transform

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

        # ── Attention pooling (used when pooling_mode in {"attn", "concat"}) ──
        if pooling_mode in ("attn", "concat"):
            self.attention_pool = AttentionPooling(self.d_model)

        # ── Head input dimension ──
        # "mean" or "attn": CLS + pooled            → 2 × d_model
        # "concat":         CLS + mean + max + attn → 4 × d_model
        in_dim = 4 * self.d_model if pooling_mode == "concat" else 2 * self.d_model

        # ── EL classification head (BCEWithLogits) ──
        # Named "classifier" to maintain checkpoint compatibility.
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

        # ── BA regression head (MSE/Huber) – optional ──
        if use_ba_head:
            self.ba_head = nn.Sequential(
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

        # Flag set by training.py; consumed in configure_model()
        self._use_compile: bool = False

    def configure_model(self) -> None:
        """
        Called by Lightning after DDP wrapping but before the first forward pass.
        ``torch.compile`` must be applied here (not in ``__init__``) so that
        DDP can wrap the original module first, and compilation sees the
        already-distributed module.
        """
        if self._use_compile:
            self.backbone = torch.compile(self.backbone)  # type: ignore[assignment]
            self._use_compile = False  # guard against double-compile on reload

    @property
    def tokenizer(self) -> EsmSequenceTokenizer:
        return self.backbone.tokenizer

    # ──────────────────────────────────────────────
    # Feature extraction
    # ──────────────────────────────────────────────
    def extract_features(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
        """
        Run ESM C forward and extract a pooled feature vector.

        The mask used for pooling excludes:
          - Position 0 (CLS/BOS token)
          - EOS token positions
          - PAD token positions

        Pooling behaviour is controlled by ``self.pooling_mode``:
          - ``"mean"``   → CLS + mask-mean  (B, 2 × d_model)
          - ``"attn"``   → CLS + attention-pool  (B, 2 × d_model)
          - ``"concat"`` → CLS + mean + max + attn  (B, 4 × d_model)

        Args:
            sequence_tokens: (B, L) token IDs including BOS/EOS.

        Returns:
            feats: (B, feat_dim) where feat_dim depends on ``pooling_mode``.
        """
        output = self.backbone(sequence_tokens=sequence_tokens)
        # output.embeddings has shape (B, L, d_model)
        embeddings = output.embeddings  # (B, L, d_model)

        # CLS embedding is always at position 0
        cls_embedding = embeddings[:, 0, :]  # (B, d_model)

        # Build mask for pooling: include only regular (non-special) tokens.
        tokenizer = self.tokenizer
        pad_id = tokenizer.pad_token_id  # padding token
        eos_id = tokenizer.eos_token_id  # end-of-sequence token

        # True → include; exclude PAD, EOS, and position 0 (CLS/BOS)
        mask = (sequence_tokens != pad_id) & (sequence_tokens != eos_id)
        mask[:, 0] = False

        if self.pooling_mode == "mean":
            mask_f = mask.unsqueeze(-1).float()         # (B, L, 1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)   # (B, 1)
            pooled = (embeddings * mask_f).sum(dim=1) / denom  # (B, d_model)
            feats = torch.cat([cls_embedding, pooled], dim=-1)  # (B, 2*d_model)

        elif self.pooling_mode == "attn":
            pooled = self.attention_pool(embeddings, mask)      # (B, d_model)
            feats = torch.cat([cls_embedding, pooled], dim=-1)  # (B, 2*d_model)

        else:  # "concat": CLS + mean + max + attn → 4 * d_model
            # Mean pooling
            mask_f = mask.unsqueeze(-1).float()         # (B, L, 1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)   # (B, 1)
            mean_pooled = (embeddings * mask_f).sum(dim=1) / denom  # (B, d_model)
            # Max pooling (mask invalid positions with -inf before max, then
            # replace any -inf result from all-masked rows with 0)
            masked_emb = embeddings.masked_fill(~mask.unsqueeze(-1), float("-inf"))
            max_pooled = masked_emb.max(dim=1).values   # (B, d_model)
            max_pooled = torch.nan_to_num(max_pooled, nan=0.0, posinf=0.0, neginf=0.0)
            # Attention pooling
            attn_pooled = self.attention_pool(embeddings, mask)  # (B, d_model)
            feats = torch.cat(
                [cls_embedding, mean_pooled, max_pooled, attn_pooled], dim=-1
            )  # (B, 4*d_model)

        return feats

    # ──────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────
    def forward(
        self,
        sequence_tokens: torch.Tensor,
        return_feats: bool = False,
        task: str = "el",
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass.

        Args:
            sequence_tokens: (B, L) tokenized peptide sequences.
            return_feats: If True, also return the pooled feature tensor.
            task: Which head to apply; ``"el"`` (default) for EL classification,
                ``"ba"`` for BA regression (requires ``use_ba_head=True``).

        Returns:
            logits: (B, 1) — EL logits or BA predictions depending on ``task``.
            feats (optional): (B, feat_dim) pooled features.
        """
        feats = self.extract_features(sequence_tokens)
        if task == "ba" and self.use_ba_head:
            logits = self.ba_head(feats)
        else:
            logits = self.classifier(feats)  # EL head (default)

        if return_feats:
            return logits, feats
        return logits

    # ──────────────────────────────────────────────
    # Loss
    # ──────────────────────────────────────────────
    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Weighted binary cross-entropy loss (EL task).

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

    def _transform_ba_label(self, ba_label: torch.Tensor) -> torch.Tensor:
        """
        Apply the configured label transform to raw BA labels.

        Transforms:
            ``"none"``      — identity (returns label as float).
            ``"log"``       — natural logarithm of the label.
            ``"neg_log50k"``— ``-log(label / 50000)`` (typical IC50 transform).

        Args:
            ba_label: Raw BA label tensor.

        Returns:
            Transformed label tensor (float32).
        """
        x = ba_label.float()
        if self.ba_label_transform == "log":
            return torch.log(x.clamp(min=1e-8))
        if self.ba_label_transform == "neg_log50k":
            return -torch.log(x.clamp(min=1e-8) / 50000.0)
        return x  # "none"

    def compute_ba_loss(
        self, ba_logits: torch.Tensor, ba_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Regression loss for the BA head (MSE or Huber).

        Args:
            ba_logits: Predicted BA values (B, 1) or (B,).
            ba_labels: Ground-truth BA values (already transformed).

        Returns:
            Scalar loss tensor.
        """
        pred = ba_logits.view(-1)
        tgt = ba_labels.view(-1)
        if self.ba_loss == "huber":
            return F.huber_loss(pred, tgt)
        return F.mse_loss(pred, tgt)

    # ──────────────────────────────────────────────
    # Training / Validation steps
    # ──────────────────────────────────────────────
    def _mil_loss(self, batch: dict) -> torch.Tensor:
        """
        Winner-takes-all MIL loss for stage-2 combined SA + MA batches.

        Memory-efficient implementation using hard argmax + no_grad strategy to
        avoid building computation graphs and storing ESM-C backbone activations
        for all K candidates simultaneously:

        - Phase A (no_grad): Score all K candidates without gradient. Use argmax
          on masked logits to identify the winner index for each MA sample.
        - Phase B (with_grad): Forward *only* the selected tokens (candidate 0
          for SA; winner candidate for MA) with full gradient, so backprop covers
          only the paths that affect the loss.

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
        ma_mask = ~is_sa

        # ── Phase A (no_grad): score all candidates to identify MA winners ──
        # Running inference without building a computation graph avoids storing
        # ESM-C backbone activations for all K*B candidates simultaneously,
        # keeping peak memory close to a single-forward-pass baseline.
        winner_idx: torch.Tensor  # populated inside the no_grad block when ma_mask.any()
        with torch.no_grad():
            logits_flat = self.forward(seq_tokens.view(B * K_max, L))  # (B*K_max, 1)
            logits_all = logits_flat.view(B, K_max)                    # (B, K_max)
            # Mask invalid candidates before argmax; ties broken by first occurrence
            logits_masked = logits_all.masked_fill(~bag_mask, float("-inf"))
            if ma_mask.any():
                winner_idx = logits_masked[ma_mask].argmax(dim=1)      # (n_ma,)

        # ── Phase B (with_grad): forward only the selected candidate tokens ──
        # Only winner / SA-0 tokens pass through the backbone with gradient,
        # so backprop is restricted to the paths that contributed to the loss.
        selected_tokens: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        # SA: use candidate index 0
        if is_sa.any():
            selected_tokens.append(seq_tokens[is_sa, 0, :])            # (n_sa, L)
            all_labels.append(labels[is_sa])

        # MA: use the winner candidate identified in Phase A
        if ma_mask.any():
            ma_tokens = seq_tokens[ma_mask]                             # (n_ma, K_max, L)
            n_ma = ma_tokens.shape[0]
            winner_tokens = ma_tokens[
                torch.arange(n_ma, device=seq_tokens.device), winner_idx, :
            ]                                                           # (n_ma, L)
            selected_tokens.append(winner_tokens)
            all_labels.append(labels[ma_mask])

        combined_tokens = torch.cat(selected_tokens, dim=0)            # (N_selected, L)
        combined_labels = torch.cat(all_labels, dim=0)                 # (N_selected,)
        selected_logits = self.forward(combined_tokens)                 # (N_selected, 1)
        return self.compute_loss(selected_logits, combined_labels)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        if "bag_mask" in batch:
            # Stage-2: MIL winner-takes-all EL loss (SA + MA combined)
            el_loss = self._mil_loss(batch)
            total_loss = self.loss_weight_el * el_loss

            # BA loss: only SA samples may carry affinity labels;
            # MA samples never have affinity, so affinity_mask is False for them.
            ba_loss = torch.tensor(0.0, device=self.device, dtype=el_loss.dtype)
            if self.use_ba_head and "affinity" in batch:
                affinity_mask = batch.get(
                    "affinity_mask",
                    torch.ones(batch["affinity"].shape[0], dtype=torch.bool, device=self.device),
                )
                # Further restrict to SA samples only (MA never carry affinity)
                sa_affinity_mask = affinity_mask & batch["is_sa"]
                if sa_affinity_mask.any():
                    # BA head operates on flat features; run a dedicated forward
                    # for the masked SA samples only (no bag dimension needed)
                    sa_tokens = batch["sequence_tokens"][sa_affinity_mask, 0, :]  # (n, L)
                    ba_feats = self.extract_features(sa_tokens)
                    ba_logits = self.ba_head(ba_feats)
                    ba_label = self._transform_ba_label(batch["affinity"][sa_affinity_mask])
                    ba_loss = self.compute_ba_loss(ba_logits, ba_label)
                    total_loss = total_loss + self.loss_weight_ba * ba_loss

            self.log("train/el_loss", el_loss, prog_bar=True)
            self.log("train/ba_loss", ba_loss, prog_bar=True)
            self.log("train/loss", total_loss, prog_bar=True)
            return total_loss

        # Stage-1 / BA training: compute shared features once
        feats = self.extract_features(batch["sequence_tokens"])
        total_loss = torch.tensor(0.0, device=self.device, dtype=feats.dtype)

        has_el = "label" in batch

        # BA: need affinity key, BA head enabled, and at least one valid label
        # (indicated by affinity_mask; if mask absent, all samples are assumed valid)
        has_ba = False
        affinity_mask: Optional[torch.Tensor] = None
        if self.use_ba_head and "affinity" in batch:
            affinity_mask = batch.get(
                "affinity_mask",
                torch.ones(batch["affinity"].shape[0], dtype=torch.bool, device=self.device),
            )
            has_ba = bool(affinity_mask.any().item())

        if not has_el and not has_ba:
            raise ValueError(
                "training_step received a batch with neither 'label' (EL) nor "
                "'affinity' (BA). Check your data pipeline."
            )

        # EL loss (present when batch contains binary EL labels)
        if has_el:
            el_logits = self.classifier(feats)
            el_loss = self.compute_loss(el_logits, batch["label"])
            total_loss = total_loss + self.loss_weight_el * el_loss
        else:
            el_loss = torch.tensor(0.0, device=self.device, dtype=feats.dtype)

        # BA loss: only over samples with a valid affinity label (affinity_mask == True)
        if has_ba:
            ba_feats = feats[affinity_mask]
            ba_logits = self.ba_head(ba_feats)
            ba_label = self._transform_ba_label(batch["affinity"][affinity_mask])
            ba_loss = self.compute_ba_loss(ba_logits, ba_label)
            total_loss = total_loss + self.loss_weight_ba * ba_loss
        else:
            ba_loss = torch.tensor(0.0, device=self.device, dtype=feats.dtype)

        self.log("train/el_loss", el_loss, prog_bar=True)
        self.log("train/ba_loss", ba_loss, prog_bar=True)
        self.log("train/loss", total_loss, prog_bar=True)
        return total_loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        feats = self.extract_features(batch["sequence_tokens"])

        # EL metrics (standard path — batch always has "label" during EL validation)
        if "label" in batch:
            el_logits = self.classifier(feats)
            loss = self.compute_loss(el_logits, batch["label"])
            self.log("val/loss", loss, prog_bar=True)
            preds = torch.sigmoid(el_logits[:, 0])
            self.el_avgp(preds, batch["label"].long(), batch["groups"])

        # BA metrics (optional — only when BA head is enabled and batch has affinity labels)
        if self.use_ba_head and "affinity" in batch:
            ba_affinity_mask = batch.get(
                "affinity_mask",
                torch.ones(batch["affinity"].shape[0], dtype=torch.bool, device=self.device),
            )
            if ba_affinity_mask.any():
                ba_logits = self.ba_head(feats[ba_affinity_mask])
                ba_label = self._transform_ba_label(batch["affinity"][ba_affinity_mask])
                ba_loss = self.compute_ba_loss(ba_logits, ba_label)
                self.log("val/ba_loss", ba_loss)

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

    Args:
        checkpoints: List of paths to ``PmhcuniModel`` checkpoint files.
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
        task: str = "el",
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Average logits across all ensemble members.

        Args:
            sequence_tokens: (B, L) tokenized peptide sequences.
            return_feats: If True, also return stacked per-model features.
            task: ``"el"`` (default) for EL classification logits,
                ``"ba"`` for BA regression predictions.

        Returns:
            stacked_logits: (n_models, B, 1) raw per-model logits.
            stacked_feats (optional): (n_models, B, feat_dim) per-model features.
        """
        all_logits = []
        all_feats = []

        for model in self.models:
            logits, feats = model(sequence_tokens, return_feats=True, task=task)
            all_logits.append(logits)
            all_feats.append(feats)

        # (n_models, B, 1)
        stacked_logits = torch.stack(all_logits, dim=0)

        if return_feats:
            stacked_feats = torch.stack(all_feats, dim=0)
            return stacked_logits, stacked_feats
        return stacked_logits
