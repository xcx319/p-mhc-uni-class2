"""
Unit tests for the new model features:
  - AttentionPooling module
  - pooling_mode validation
  - _transform_ba_label
  - compute_ba_loss
  - affinity/affinity_mask batch handling in training/validation steps
  - lable/label column compatibility in data loading

These tests do NOT require the ESM C backbone to be downloaded.

Run:
    pytest tests/test_new_features.py -v
"""

import csv
import os
import tempfile

import torch
import pytest
from collections import OrderedDict

from pmhcuni.model import AttentionPooling, _POOLING_MODES, PmhcuniModel


# ─────────────────────────────────────────────────────────────────────────────
# AttentionPooling
# ─────────────────────────────────────────────────────────────────────────────

def test_attention_pooling_shape():
    """AttentionPooling output shape matches (B, d_model)."""
    B, L, D = 4, 12, 64
    pool = AttentionPooling(d_model=D)
    embeddings = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[:, 0] = False   # CLS excluded
    mask[:, -1] = False  # EOS excluded

    out = pool(embeddings, mask)
    assert out.shape == (B, D), f"Expected ({B}, {D}), got {out.shape}"


def test_attention_pooling_all_masked_no_nan():
    """AttentionPooling produces no NaN when every position is masked."""
    B, L, D = 2, 8, 32
    pool = AttentionPooling(d_model=D)
    embeddings = torch.randn(B, L, D)
    mask = torch.zeros(B, L, dtype=torch.bool)  # all False

    out = pool(embeddings, mask)
    assert not torch.isnan(out).any(), "Output must not contain NaN for all-masked input"
    assert out.shape == (B, D)


def test_attention_pooling_single_valid_position():
    """With one valid position, pooling must return that exact embedding."""
    D = 16
    pool = AttentionPooling(d_model=D)
    # Zero out the projection so softmax weights are uniform among valid positions
    pool.attn_proj.weight.data.zero_()

    embeddings = torch.zeros(1, 5, D)
    embeddings[0, 2, :] = 1.0  # only position 2 is non-zero

    mask = torch.zeros(1, 5, dtype=torch.bool)
    mask[0, 2] = True  # only position 2 is valid

    out = pool(embeddings, mask)
    expected = embeddings[0, 2, :].unsqueeze(0)
    assert torch.allclose(out, expected), "Single valid position should return its own embedding"


# ─────────────────────────────────────────────────────────────────────────────
# Pooling modes constant
# ─────────────────────────────────────────────────────────────────────────────

def test_pooling_modes_constant():
    assert "mean" in _POOLING_MODES
    assert "attn" in _POOLING_MODES
    assert "concat" in _POOLING_MODES


# ─────────────────────────────────────────────────────────────────────────────
# BA label transform
# ─────────────────────────────────────────────────────────────────────────────

class _FakeModel:
    """Minimal stub to call PmhcuniModel methods without ESM backbone."""
    def __init__(self, ba_label_transform="none", ba_loss="mse"):
        self.ba_label_transform = ba_label_transform
        self.ba_loss = ba_loss


def test_ba_label_transform_none():
    m = _FakeModel(ba_label_transform="none")
    t = torch.tensor([1.0, 100.0, 500.0])
    out = PmhcuniModel._transform_ba_label(m, t)
    assert torch.allclose(out, t.float())


def test_ba_label_transform_log():
    m = _FakeModel(ba_label_transform="log")
    t = torch.tensor([1.0, 100.0, 500.0])
    out = PmhcuniModel._transform_ba_label(m, t)
    assert torch.allclose(out, torch.log(t))


def test_ba_label_transform_neg_log50k():
    m = _FakeModel(ba_label_transform="neg_log50k")
    t = torch.tensor([50000.0, 500.0, 5.0])
    out = PmhcuniModel._transform_ba_label(m, t)
    expected = -torch.log(t / 50000.0)
    assert torch.allclose(out, expected)


def test_ba_label_transform_clamps_zeros():
    """Transforms involving log must clamp near-zero values and not produce -inf/NaN."""
    for transform in ("log", "neg_log50k"):
        m = _FakeModel(ba_label_transform=transform)
        t = torch.tensor([0.0, 1e-10, 1.0])
        out = PmhcuniModel._transform_ba_label(m, t)
        assert not torch.isnan(out).any(), f"{transform}: NaN for near-zero label"
        assert not torch.isinf(out).any(), f"{transform}: Inf for near-zero label"


# ─────────────────────────────────────────────────────────────────────────────
# BA loss
# ─────────────────────────────────────────────────────────────────────────────

def test_compute_ba_loss_mse_perfect():
    m = _FakeModel(ba_loss="mse")
    pred = torch.tensor([1.0, 2.0, 3.0])
    loss = PmhcuniModel.compute_ba_loss(m, pred, pred.clone())
    assert abs(loss.item()) < 1e-6, "Perfect MSE prediction should be ~0"


def test_compute_ba_loss_mse_nonzero():
    m = _FakeModel(ba_loss="mse")
    pred = torch.tensor([1.0, 2.0, 3.0])
    tgt = torch.tensor([2.0, 3.0, 4.0])
    loss = PmhcuniModel.compute_ba_loss(m, pred, tgt)
    assert loss.item() > 0


def test_compute_ba_loss_huber_perfect():
    m = _FakeModel(ba_loss="huber")
    pred = torch.tensor([1.0, 2.0, 3.0])
    loss = PmhcuniModel.compute_ba_loss(m, pred, pred.clone())
    assert abs(loss.item()) < 1e-6


def test_compute_ba_loss_huber_nonzero():
    m = _FakeModel(ba_loss="huber")
    pred = torch.tensor([1.0, 2.0, 3.0])
    tgt = torch.tensor([2.0, 3.0, 4.0])
    loss = PmhcuniModel.compute_ba_loss(m, pred, tgt)
    assert loss.item() > 0


def test_compute_ba_loss_accepts_batched_logits():
    """compute_ba_loss handles (B, 1) shaped logits for both MSE and Huber."""
    pred = torch.tensor([[1.0], [2.0], [3.0]])   # (B, 1)
    tgt = torch.tensor([1.0, 2.0, 3.0])          # (B,)

    for loss_type in ("mse", "huber"):
        m = _FakeModel(ba_loss=loss_type)
        loss = PmhcuniModel.compute_ba_loss(m, pred, tgt)
        assert abs(loss.item()) < 1e-6, f"{loss_type}: perfect prediction should give ~0"


# ─────────────────────────────────────────────────────────────────────────────
# Data loading: lable/label column compatibility and affinity handling
# ─────────────────────────────────────────────────────────────────────────────

ALLELE_SEQS = OrderedDict({
    # 24-char prefix + 10 'A' padding to reach a realistic pseudo-sequence length
    "HLA-A0201": "MAVMAPRTLLLLLSGALALTQTWA" + "A" * 10,
})


def _write_csv(path: str, rows: list, fieldnames: list) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_pmhcuni_dataset_lable_column():
    """PmhcuniDataset reads EL labels from 'lable' column (user's spelling)."""
    from pmhcuni.data import PmhcuniDataset

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "data.csv")
        _write_csv(path, [
            {"sequence": "SIINFEKL", "mhc": "HLA-A0201", "lable": "1"},
            {"sequence": "GILGFVFTL", "mhc": "HLA-A0201", "lable": "0"},
        ] * 25, fieldnames=["sequence", "mhc", "lable"])

        dm = PmhcuniDataset(
            path=path,
            allele_sequences=ALLELE_SEQS,
            batch_size=4,
            num_workers=0,
        )
        assert dm._label_col == "lable"
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert "label" in batch
        assert batch["label"].shape[0] > 0
        assert not torch.isnan(batch["label"]).any()


def test_pmhcuni_dataset_label_column_fallback():
    """PmhcuniDataset falls back to 'label' column when 'lable' is absent."""
    from pmhcuni.data import PmhcuniDataset

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "data.csv")
        _write_csv(path, [
            {"sequence": "SIINFEKL", "mhc": "HLA-A0201", "label": "1"},
            {"sequence": "GILGFVFTL", "mhc": "HLA-A0201", "label": "0"},
        ] * 25, fieldnames=["sequence", "mhc", "label"])

        dm = PmhcuniDataset(
            path=path,
            allele_sequences=ALLELE_SEQS,
            batch_size=4,
            num_workers=0,
        )
        assert dm._label_col == "label"
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert "label" in batch


def test_pmhcuni_dataset_affinity_present():
    """PmhcuniDataset produces affinity and affinity_mask when affinity column exists."""
    from pmhcuni.data import PmhcuniDataset

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "data.csv")
        rows = [
            {"sequence": "SIINFEKL", "mhc": "HLA-A0201", "lable": "1", "affinity": "0.8"},
            {"sequence": "GILGFVFTL", "mhc": "HLA-A0201", "lable": "0", "affinity": ""},
        ] * 25
        _write_csv(path, rows, fieldnames=["sequence", "mhc", "lable", "affinity"])

        dm = PmhcuniDataset(
            path=path,
            allele_sequences=ALLELE_SEQS,
            batch_size=50,
            num_workers=0,
        )
        assert dm._has_affinity is True
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert "affinity" in batch, "batch must contain 'affinity' key"
        assert "affinity_mask" in batch, "batch must contain 'affinity_mask' key"
        assert batch["affinity"].dtype == torch.float32
        assert batch["affinity_mask"].dtype == torch.bool
        # Some samples have affinity (0.8), some don't (empty → mask=False)
        assert batch["affinity_mask"].any(), "at least one sample should have affinity"
        assert not batch["affinity_mask"].all(), "at least one sample should lack affinity"


def test_pmhcuni_dataset_no_affinity_column():
    """PmhcuniDataset omits affinity/affinity_mask when affinity column is absent."""
    from pmhcuni.data import PmhcuniDataset

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "data.csv")
        _write_csv(path, [
            {"sequence": "SIINFEKL", "mhc": "HLA-A0201", "label": "1"},
            {"sequence": "GILGFVFTL", "mhc": "HLA-A0201", "label": "0"},
        ] * 25, fieldnames=["sequence", "mhc", "label"])

        dm = PmhcuniDataset(
            path=path,
            allele_sequences=ALLELE_SEQS,
            batch_size=4,
            num_workers=0,
        )
        assert dm._has_affinity is False
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert "affinity" not in batch
        assert "affinity_mask" not in batch
