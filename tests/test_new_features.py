"""
Unit tests for the new model features:
  - AttentionPooling module
  - pooling_mode validation
  - _transform_ba_label
  - compute_ba_loss
  - affinity/affinity_mask batch handling in training/validation steps
  - lable/label column compatibility in data loading
  - _mil_loss hard argmax + no_grad strategy (Stage-2 MIL)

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


# ─────────────────────────────────────────────────────────────────────────────
# _mil_loss: hard argmax + no_grad strategy (Stage-2 MIL)
# ─────────────────────────────────────────────────────────────────────────────

class _MilFakeModel:
    """
    Lightweight stub that binds PmhcuniModel._mil_loss and compute_loss without
    requiring the ESM-C backbone.  The ``forward`` method returns slices of a
    caller-supplied logits tensor so tests can inject arbitrary scores.
    """

    _pos_weight_value = None

    def __init__(self, all_logits: torch.Tensor):
        """
        Args:
            all_logits: 1-D or (N, 1) tensor of logit values returned in order
                        across successive ``forward`` calls.
        """
        self._all_logits = all_logits.view(-1, 1)
        self._offset = 0
        # Record grad-enabled state for each forward call
        self.grad_enabled_log: list[bool] = []

    def forward(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
        n = sequence_tokens.shape[0]
        self.grad_enabled_log.append(torch.is_grad_enabled())
        chunk = self._all_logits[self._offset : self._offset + n]
        self._offset += n
        return chunk

    compute_loss = PmhcuniModel.compute_loss
    _mil_loss = PmhcuniModel._mil_loss


def _make_batch(
    B: int,
    K_max: int,
    L: int,
    is_sa: list[bool],
    k_valid: list[int],
    labels: list[float],
) -> dict:
    """Helper: build a minimal Stage-2 batch with integer token IDs."""
    seq_tokens = torch.zeros(B, K_max, L, dtype=torch.long)
    bag_mask = torch.zeros(B, K_max, dtype=torch.bool)
    for i, k in enumerate(k_valid):
        bag_mask[i, :k] = True
    return {
        "sequence_tokens": seq_tokens,
        "bag_mask": bag_mask,
        "label": torch.tensor(labels, dtype=torch.float32),
        "is_sa": torch.tensor(is_sa, dtype=torch.bool),
    }


def test_mil_loss_no_grad_phase_A_and_grad_phase_B():
    """
    Phase A (all-candidate scoring) must run with grad disabled;
    Phase B (selected-token forward) must run with grad enabled.
    """
    B, K_max, L = 2, 3, 5
    # Phase A needs B*K_max = 6 logits; Phase B needs 2 (one SA + one MA winner)
    all_logits = torch.zeros(B * K_max + 2, 1)
    model = _MilFakeModel(all_logits)

    batch = _make_batch(
        B=B, K_max=K_max, L=L,
        is_sa=[True, False],
        k_valid=[1, 3],
        labels=[1.0, 1.0],
    )
    model._mil_loss(batch)

    assert len(model.grad_enabled_log) == 2, "Expected exactly 2 forward calls"
    # First call is Phase A (no_grad context)
    assert not model.grad_enabled_log[0], "Phase A forward must run inside no_grad"
    # Second call is Phase B (normal grad context)
    assert model.grad_enabled_log[1], "Phase B forward must run with grad enabled"


def test_mil_loss_winner_selection():
    """
    MA winner should be the candidate with the highest logit among valid ones.
    The Phase-B forward must receive the token slice corresponding to the winner.
    """
    B, K_max, L = 1, 3, 5
    # Set up: one MA sample with 3 valid candidates
    # Candidate 1 has the highest logit → winner_idx should be 1
    phase_a_logits = torch.tensor([[-1.0], [2.0], [0.5]])   # (3, 1) — one per K_max candidate
    phase_b_logit  = torch.tensor([[0.0]])                   # placeholder for Phase B
    all_logits = torch.cat([phase_a_logits, phase_b_logit], dim=0)  # (4, 1)

    # Give each candidate a distinct token so we can verify which one was selected
    seq_tokens = torch.zeros(B, K_max, L, dtype=torch.long)
    for k in range(K_max):
        seq_tokens[0, k, :] = k + 1   # candidate 0 → all 1s, 1 → all 2s, 2 → all 3s

    received_tokens: list[torch.Tensor] = []

    class _SpyModel(_MilFakeModel):
        def forward(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
            received_tokens.append(sequence_tokens.clone())
            return super().forward(sequence_tokens)

    model = _SpyModel(all_logits)
    batch = {
        "sequence_tokens": seq_tokens,
        "bag_mask": torch.ones(B, K_max, dtype=torch.bool),
        "label": torch.tensor([1.0]),
        "is_sa": torch.tensor([False]),
    }
    model._mil_loss(batch)

    # Phase B receives the winner token (candidate index 1 → all 2s)
    assert len(received_tokens) == 2
    phase_b_input = received_tokens[1]          # (1, L)
    assert phase_b_input.shape == (1, L)
    assert phase_b_input[0, 0].item() == 2, (
        f"Expected winner candidate 1 (token value 2), got {phase_b_input[0, 0].item()}"
    )


def test_mil_loss_sa_uses_candidate_zero():
    """SA samples must always use candidate index 0 in Phase B."""
    B, K_max, L = 1, 3, 5
    phase_a_logits = torch.zeros(K_max, 1)
    phase_b_logit  = torch.zeros(1, 1)
    all_logits = torch.cat([phase_a_logits, phase_b_logit], dim=0)

    seq_tokens = torch.zeros(B, K_max, L, dtype=torch.long)
    for k in range(K_max):
        seq_tokens[0, k, :] = k + 10   # candidate 0 → 10, 1 → 11, 2 → 12

    received_tokens: list[torch.Tensor] = []

    class _SpyModel(_MilFakeModel):
        def forward(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
            received_tokens.append(sequence_tokens.clone())
            return super().forward(sequence_tokens)

    model = _SpyModel(all_logits)
    batch = {
        "sequence_tokens": seq_tokens,
        "bag_mask": torch.ones(B, K_max, dtype=torch.bool),
        "label": torch.tensor([1.0]),
        "is_sa": torch.tensor([True]),
    }
    model._mil_loss(batch)

    # Phase B receives candidate 0 (token value 10)
    phase_b_input = received_tokens[1]
    assert phase_b_input[0, 0].item() == 10, (
        f"SA sample should use candidate 0 (token value 10), got {phase_b_input[0, 0].item()}"
    )


def test_mil_loss_mixed_batch_correct_label_order():
    """
    In a mixed SA+MA batch, the combined_labels fed to compute_loss must
    match the order: SA labels first, then MA labels (mirroring token order).
    """
    B, K_max, L = 3, 2, 4
    # Samples: SA(label=0), MA(label=1), SA(label=0)
    is_sa = [True, False, True]
    labels = [0.0, 1.0, 0.0]

    phase_a_logits = torch.zeros(B * K_max, 1)   # B*K_max logits for Phase A
    phase_b_logits = torch.zeros(3, 1)            # 3 selected (2 SA + 1 MA)
    all_logits = torch.cat([phase_a_logits, phase_b_logits], dim=0)

    captured_labels: list[torch.Tensor] = []

    class _SpyModel(_MilFakeModel):
        def compute_loss(self, logits, lbl):
            captured_labels.append(lbl.clone())
            return PmhcuniModel.compute_loss(self, logits, lbl)

    model = _SpyModel(all_logits)
    batch = _make_batch(B=B, K_max=K_max, L=L, is_sa=is_sa, k_valid=[1, 2, 1], labels=labels)
    model._mil_loss(batch)

    assert len(captured_labels) == 1
    combined = captured_labels[0]
    # SA items come first (labels 0.0, 0.0), then MA (label 1.0)
    assert combined.shape == (3,)
    assert combined[0].item() == 0.0
    assert combined[1].item() == 0.0
    assert combined[2].item() == 1.0


def test_mil_loss_invalid_candidates_excluded_from_argmax():
    """
    Candidates with bag_mask=False must be excluded from argmax winner selection,
    even if their (noise) logit would otherwise be highest.
    """
    B, K_max, L = 1, 3, 4
    # Phase A: candidate 2 has highest score but is masked out → winner must be 0
    phase_a_logits = torch.tensor([[0.5], [0.3], [99.0]])  # idx 2 masked
    phase_b_logit  = torch.zeros(1, 1)
    all_logits = torch.cat([phase_a_logits, phase_b_logit], dim=0)

    seq_tokens = torch.zeros(B, K_max, L, dtype=torch.long)
    for k in range(K_max):
        seq_tokens[0, k, :] = k + 1   # token value == candidate index + 1

    received_tokens: list[torch.Tensor] = []

    class _SpyModel(_MilFakeModel):
        def forward(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
            received_tokens.append(sequence_tokens.clone())
            return super().forward(sequence_tokens)

    model = _SpyModel(all_logits)
    bag_mask = torch.tensor([[True, True, False]])  # candidate 2 is invalid
    batch = {
        "sequence_tokens": seq_tokens,
        "bag_mask": bag_mask,
        "label": torch.tensor([1.0]),
        "is_sa": torch.tensor([False]),
    }
    model._mil_loss(batch)

    # Winner should be candidate 0 (token value 1) because candidate 2 is masked
    phase_b_input = received_tokens[1]
    assert phase_b_input[0, 0].item() == 1, (
        f"Expected winner candidate 0 (token value 1), got {phase_b_input[0, 0].item()}"
    )


def test_mil_loss_returns_scalar():
    """_mil_loss must return a scalar (0-dimensional) tensor."""
    B, K_max, L = 2, 2, 4
    all_logits = torch.zeros(B * K_max + 2, 1)
    model = _MilFakeModel(all_logits)
    batch = _make_batch(B=B, K_max=K_max, L=L, is_sa=[True, False], k_valid=[1, 2], labels=[1.0, 1.0])
    loss = model._mil_loss(batch)
    assert loss.ndim == 0, f"Loss must be a scalar, got shape {loss.shape}"


def test_mil_loss_backward():
    """
    With a real (but tiny) linear model, loss.backward() must succeed and
    produce non-zero gradients for the model parameters.
    """
    torch.manual_seed(42)
    L = 4

    class _LinearModel:
        """Minimal linear model that computes a logit from token IDs."""
        _pos_weight_value = None

        def __init__(self):
            self.weight = torch.randn(L, 1, requires_grad=True)

        def forward(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
            # Simple sum-of-embedding projection (just for gradient flow test)
            x = sequence_tokens.float()          # (N, L)
            return x @ self.weight               # (N, 1)

        compute_loss = PmhcuniModel.compute_loss
        _mil_loss = PmhcuniModel._mil_loss

    B, K_max = 2, 3
    model = _LinearModel()
    batch = _make_batch(B=B, K_max=K_max, L=L, is_sa=[True, False], k_valid=[1, 3], labels=[0.0, 1.0])
    # Use distinct token values so there is a clear argmax winner
    for b in range(B):
        for k in range(K_max):
            batch["sequence_tokens"][b, k, :] = b * K_max + k + 1

    loss = model._mil_loss(batch)
    loss.backward()

    assert model.weight.grad is not None, "weight.grad must not be None after backward"
    assert model.weight.grad.abs().sum().item() > 0, "weight.grad must be non-zero"


# ─────────────────────────────────────────────────────────────────────────────
# MHC Class II two-chain support
# ─────────────────────────────────────────────────────────────────────────────

# Mock class II allele sequences: alpha and beta chains keyed separately
ALLELE_SEQS_CLASS2_SPLIT = OrderedDict({
    "HLA-DRA*01:01 alpha": "MAVMAPRTLLLLLSGALALTQTWA" + "A" * 10,
    "HLA-DRA*01:01 beta": "MRVTAPRTLLLLSGALALTETWAG" + "A" * 10,
    "HLA-DRB1*01:01 alpha": "MAVMAPRTLLLLLSGALALTQTWB" + "A" * 10,
    "HLA-DRB1*01:01 beta": "MRVTAPRTLLLLSGALALTETWAC" + "A" * 10,
})

# Mock class II allele sequences: slash-separated chain names
ALLELE_SEQS_CLASS2_SLASH = OrderedDict({
    "HLA-DRA*01:01": "MAVMAPRTLLLLLSGALALTQTWA" + "A" * 10,
    "DRB1*01:01": "MRVTAPRTLLLLSGALALTETWAG" + "A" * 10,
    "HLA-DRA*01:02": "MAVMAPRTLLLLLSGALALTQTWB" + "A" * 10,
    "DRB1*01:02": "MRVTAPRTLLLLSGALALTETWAC" + "A" * 10,
})


def test_pmhcuni_dataset_class2_split_keys():
    """PmhcuniDataset auto-detects class II '<name> alpha'/'<name> beta' keys."""
    from pmhcuni.data import PmhcuniDataset

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "data.csv")
        _write_csv(path, [
            {"sequence": "SIINFEKL", "mhc": "HLA-DRA*01:01", "label": "1"},
            {"sequence": "GILGFVFTL", "mhc": "HLA-DRA*01:01", "label": "0"},
        ] * 25, fieldnames=["sequence", "mhc", "label"])

        dm = PmhcuniDataset(
            path=path,
            allele_sequences=ALLELE_SEQS_CLASS2_SPLIT,
            batch_size=4,
            num_workers=0,
        )
        # Two-chain mode: max_mhc_tokens = 2 * MIN_LEN + 1
        from pmhcuni.data import MIN_LEN
        assert dm.max_mhc_tokens == 2 * MIN_LEN + 1
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert "sequence_tokens" in batch
        assert batch["sequence_tokens"].ndim == 2
        # All sequences in the batch should have the same length
        assert batch["sequence_tokens"].shape[1] > 0


def test_pmhcuni_dataset_class2_slash_format():
    """PmhcuniDataset handles 'alpha/beta' slash-separated MHC names."""
    from pmhcuni.data import PmhcuniDataset

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "data.csv")
        _write_csv(path, [
            {"sequence": "SIINFEKL", "mhc": "HLA-DRA*01:01/DRB1*01:01", "label": "1"},
            {"sequence": "GILGFVFTL", "mhc": "HLA-DRA*01:01/DRB1*01:02", "label": "0"},
        ] * 25, fieldnames=["sequence", "mhc", "label"])

        dm = PmhcuniDataset(
            path=path,
            allele_sequences=ALLELE_SEQS_CLASS2_SLASH,
            batch_size=4,
            num_workers=0,
        )
        from pmhcuni.data import MIN_LEN
        assert dm.max_mhc_tokens == 2 * MIN_LEN + 1
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert "sequence_tokens" in batch
        assert batch["sequence_tokens"].ndim == 2


def test_build_mhc_tokens_standalone_slash():
    """_build_mhc_tokens_standalone handles slash-separated names correctly."""
    from pmhcuni.data import _build_mhc_tokens_standalone
    from esm.tokenization import EsmSequenceTokenizer

    tokenizer = EsmSequenceTokenizer()
    chain_break_id = tokenizer.chain_break_token_id

    tokens = _build_mhc_tokens_standalone(
        "HLA-DRA*01:01/DRB1*01:01",
        ALLELE_SEQS_CLASS2_SLASH,
        tokenizer,
        chain_break_id,
    )
    # Tokens should contain a chain_break_id in the middle
    assert chain_break_id in tokens
    assert isinstance(tokens, list)


def test_build_mhc_tokens_standalone_split_keys():
    """_build_mhc_tokens_standalone handles '<name> alpha'/'<name> beta' format."""
    from pmhcuni.data import _build_mhc_tokens_standalone
    from esm.tokenization import EsmSequenceTokenizer

    tokenizer = EsmSequenceTokenizer()
    chain_break_id = tokenizer.chain_break_token_id

    tokens = _build_mhc_tokens_standalone(
        "HLA-DRA*01:01",
        ALLELE_SEQS_CLASS2_SPLIT,
        tokenizer,
        chain_break_id,
    )
    assert chain_break_id in tokens


def test_detect_two_chain():
    """_detect_two_chain correctly identifies class II alleles."""
    from pmhcuni.data import _detect_two_chain

    # Slash format
    assert _detect_two_chain(["HLA-DRA*01:01/DRB1*01:01"], {}) is True

    # Split keys format
    assert _detect_two_chain(
        ["HLA-DRA*01:01"],
        ALLELE_SEQS_CLASS2_SPLIT,
    ) is True

    # Class I (single chain, direct key)
    assert _detect_two_chain(
        ["HLA-A0201"],
        ALLELE_SEQS,
    ) is False
