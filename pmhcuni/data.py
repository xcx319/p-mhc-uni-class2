"""
Dataset and DataModule for peptide-MHC eluted ligand prediction.

Uses the ESM C tokenizer (EsmSequenceTokenizer) from evolutionaryscale/esm.
"""

from __future__ import annotations

import csv
import math
import random
import itertools
from typing import Any, Callable, List, Optional
from collections import OrderedDict

import torch
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split

from esm.tokenization import EsmSequenceTokenizer


# ──────────────────────────────────────────────────
# HLA pseudo-sequence definitions (minimal example)
# In practice, import from your own allele sequence file.
# ──────────────────────────────────────────────────
MIN_LEN = 180  # pseudo-sequence truncation length per chain


class DataView:
    """Lazy view over a split of the dataset."""

    def __init__(self, data: list[dict], process: Callable, split: str):
        self.data = data
        self.process = process
        self.split = split

    def __getitem__(self, index: int) -> Any:
        return self.process(self.data[index], split=self.split)

    def __len__(self) -> int:
        return len(self.data)


class BalancedBatchSampler(torch.utils.data.Sampler):
    """
    Two-pool balanced batch sampler for imbalanced binary classification.

    Pre-builds positive and negative index pools from the label list, then for
    each batch draws ``n_pos`` positives and ``n_neg`` negatives.  Positives
    are drawn **without replacement** within an epoch (a random permutation is
    consumed in order; when exhausted it is reshuffled and the next pass
    begins, so each positive appears at most once before any is repeated).
    Negatives are drawn **with replacement** to ensure a stable supply.  This
    achieves approximately ``pos_frac_target`` positives per batch and avoids
    the ``torch.multinomial`` 2^24-category limit that causes
    ``WeightedRandomSampler`` to crash on large datasets.

    DDP behaviour: each rank generates the *same* global batch index list
    (identical seed per epoch), then slices out its own shard of size
    ``batch_size // num_ranks``.  This mirrors ``DistributedSampler`` so
    every sample is covered without duplicates across ranks.  The ``rank``
    and ``num_ranks`` values should be updated before each epoch via
    ``set_epoch`` (PyTorch Lightning calls this automatically).  Because the
    sampler already handles distribution, the DataLoader must be created with
    ``shuffle=False`` and no additional ``DistributedSampler``; inform
    Lightning by returning the DataLoader with ``use_distributed_sampler=False``
    or by setting the DataModule's ``_log_hyperparams`` flag (see usage in
    ``PmhcuniDataset.train_dataloader``).

    Args:
        labels: Binary label list/sequence (1 = positive, 0 = negative).
        batch_size: *Global* total samples per batch (across all ranks).
        pos_frac_target: Target fraction of positives per batch (default 0.2).
        num_batches: Number of batches (steps) per epoch.  If ``None``,
            defaults to ``ceil(len(labels) / batch_size)``.
        seed: Base random seed.  The effective seed per epoch is
            ``seed + epoch``.
        rank: Process rank for distributed training (default 0).
        num_ranks: Total number of processes (default 1).
    """

    def __init__(
        self,
        labels: list,
        batch_size: int,
        pos_frac_target: float = 0.2,
        num_batches: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        num_ranks: int = 1,
    ):
        self.batch_size = batch_size          # per-rank local batch size
        self.global_batch_size = batch_size * max(num_ranks, 1)
        self.pos_frac_target = pos_frac_target
        self.seed = seed
        self.rank = rank
        self.num_ranks = num_ranks
        self._epoch = 0

        # Build positive and negative index pools
        self._pos_indices = [i for i, lbl in enumerate(labels) if lbl > 0.5]
        self._neg_indices = [i for i, lbl in enumerate(labels) if lbl <= 0.5]

        if not self._pos_indices:
            raise ValueError("BalancedBatchSampler: no positive samples found.")
        if not self._neg_indices:
            raise ValueError("BalancedBatchSampler: no negative samples found.")

        # n_pos / n_neg are defined over the global batch
        self.n_pos = max(1, round(self.global_batch_size * pos_frac_target))
        self.n_neg = self.global_batch_size - self.n_pos

        if num_batches is None:
            num_batches = math.ceil(len(self._pos_indices) / self.n_pos)
        self.num_batches = num_batches

    # ------------------------------------------------------------------
    # Lightning / DistributedSampler compatibility
    # ------------------------------------------------------------------
    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for reproducible per-epoch randomisation."""
        self._epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        # All ranks share the same seed → same global batch order.
        # Each rank then slices its own contiguous shard from each global batch.
        rng = random.Random(self.seed + self._epoch)
        # Auto-advance epoch so successive calls without set_epoch still differ
        self._epoch += 1

        # Positive pool: without replacement within epoch; reshuffle when exhausted
        pos_pool = list(self._pos_indices)
        rng.shuffle(pos_pool)
        pos_cursor = 0

        for _ in range(self.num_batches):
            # Draw n_pos positives without replacement; reshuffle pool when depleted
            pos_batch = []
            while len(pos_batch) < self.n_pos:
                if pos_cursor >= len(pos_pool):
                    rng.shuffle(pos_pool)
                    pos_cursor = 0
                take = min(self.n_pos - len(pos_batch), len(pos_pool) - pos_cursor)
                pos_batch.extend(pos_pool[pos_cursor:pos_cursor + take])
                pos_cursor += take

            # Draw n_neg negatives with replacement (large pool, stable supply)
            neg_batch = rng.choices(self._neg_indices, k=self.n_neg)

            global_batch = pos_batch + neg_batch
            rng.shuffle(global_batch)

            # Slice this rank's shard from the global batch
            start = self.rank * self.batch_size
            end = start + self.batch_size
            yield global_batch[start:end]


class PmhcuniDataset(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for peptide eluted-ligand data.

    Expects a CSV with at least columns: pep, mhc, label.

    Args:
        path: Path to training CSV.
        allele_sequences: OrderedDict mapping allele names to pseudo-sequences.
        batch_size: Batch size.
        num_workers: Number of DataLoader workers.
        pin_memory: Whether to pin CUDA memory.
        min_epitope_len: Minimum peptide length.
        max_epitope_len: Maximum peptide length.
        balance_sampling: If True, use :class:`BalancedBatchSampler` to
            balance positive/negative samples in the training DataLoader.
            Stage-1 SA data is highly imbalanced (~98% negatives); this
            option resamples to approximately ``pos_frac_target`` positives
            per batch using a two-pool strategy (draws from separate positive
            and negative index pools with replacement).  Has no effect on
            validation.
        pos_frac_target: Target fraction of positives when
            ``balance_sampling=True`` (default 0.2 ≈ 1 positive per 4
            negatives, i.e., neg:pos = 4:1).  Set ``model.pos_frac`` to
            the same value so ``pos_weight`` matches the resampled ratio.
        steps_per_epoch: Number of batches per epoch when
            ``balance_sampling=True``.  Passed as ``num_batches`` to
            :class:`BalancedBatchSampler`.  If ``None``, defaults to
            ``ceil(len(train_split) / batch_size)``.
    """

    def __init__(
        self,
        path: str,
        allele_sequences: OrderedDict[str, str],
        batch_size: int = 64,
        num_workers: int = 2,
        pin_memory: bool = True,
        min_epitope_len: int = 8,
        max_epitope_len: int = 15,
        balance_sampling: bool = False,
        pos_frac_target: float = 0.2,
        steps_per_epoch: Optional[int] = None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.min_epitope_len = min_epitope_len
        self.max_epitope_len = max_epitope_len
        self.balance_sampling = balance_sampling
        self.pos_frac_target = pos_frac_target
        self.steps_per_epoch = steps_per_epoch

        # ── Tokenizer from ESM C ──
        self.tokenizer = EsmSequenceTokenizer()
        self.pad_id = self.tokenizer.pad_token_id
        self.cls_id = self.tokenizer.cls_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.mask_id = self.tokenizer.mask_token_id
        self.chain_break_id = self.tokenizer.chain_break_token_id

        # ── Allele info ──
        self.allele_sequences = allele_sequences

        # ── Load & filter data ──
        with open(path, "r") as f:
            raw = list(csv.DictReader(f))

        raw = [
            s for s in raw
            if min_epitope_len <= len(s["sequence"]) <= max_epitope_len
        ]

        # ── Auto-detect MHC class II two-chain mode ──
        # Two-chain mode is activated when MHC names use "alpha/beta" format
        # or when the allele_sequences dict contains "<name> alpha" / "<name> beta" entries.
        mhc_names = list(OrderedDict.fromkeys(s["mhc"] for s in raw))
        use_two_chain = any("/" in name for name in mhc_names)
        if not use_two_chain:
            for name in mhc_names:
                if (
                    f"{name} alpha" in self.allele_sequences
                    and f"{name} beta" in self.allele_sequences
                ):
                    use_two_chain = True
                    break

        self.max_mhc_tokens = (2 * MIN_LEN + 1) if use_two_chain else MIN_LEN

        # Map MHC groups for metrics
        if use_two_chain:
            self.group_map = OrderedDict((i, k) for i, k in enumerate(mhc_names))
        elif self.allele_sequences:
            self.group_map = OrderedDict(
                (i, k) for i, k in enumerate(self.allele_sequences.keys())
            )
        else:
            self.group_map = OrderedDict((i, k) for i, k in enumerate(mhc_names))
        self.group_map_inv = OrderedDict(
            (k, i) for i, k in self.group_map.items()
        )

        # Detect EL label column: 'lable' (user convention) takes priority, then 'label'
        self._label_col: str = "lable" if raw and "lable" in raw[0] else "label"
        # Detect optional BA affinity column (values are 1-log50k, range [0, 1])
        self._has_affinity: bool = bool(raw and "affinity" in raw[0])

        self._train, self._val = train_test_split(
            raw, test_size=0.05, random_state=42
        )
        self._test: list = []

        # Cache training labels for BalancedBatchSampler (built in setup())
        self._train_labels: list[float] = [
            float(s.get(self._label_col) or s.get("label") or 0.0)
            for s in self._train
        ]
        n_pos = sum(1 for lbl in self._train_labels if lbl > 0.5)
        n_neg = len(self._train_labels) - n_pos
        pos_frac_real = n_pos / max(len(self._train_labels), 1)
        print(f"Train length: {len(self._train)}")
        print(f"Val length:   {len(self._val)}")
        print(f"Train label distribution: pos={n_pos}, neg={n_neg}, "
              f"pos_frac={pos_frac_real:.4f}")
        if balance_sampling:
            neg_to_pos_ratio = (1.0 - pos_frac_target) / pos_frac_target
            print(f"Balance sampling enabled: target pos_frac={pos_frac_target:.2f} "
                  f"(neg:pos ≈ {neg_to_pos_ratio:.1f}:1) — "
                  f"set model.pos_frac={pos_frac_target} to match pos_weight")

    # ──────────────────────────────────────────────
    # Processing
    # ──────────────────────────────────────────────
    def _tokenize_sequence(self, seq: str, add_special_tokens: bool = True) -> torch.Tensor:
        """Tokenize a single sequence with BOS/EOS using the ESM C tokenizer."""
        encoded = self.tokenizer.encode(seq, add_special_tokens = add_special_tokens)
        return encoded

    def _get_chain_sequence(self, chain_name: str) -> str:
        """Resolve a single MHC chain sequence by name."""
        if chain_name in self.allele_sequences:
            return self.allele_sequences[chain_name][:MIN_LEN]

        if not chain_name.startswith("HLA-"):
            prefixed = f"HLA-{chain_name}"
            if prefixed in self.allele_sequences:
                return self.allele_sequences[prefixed][:MIN_LEN]

        raise KeyError(
            f"Chain '{chain_name}' not found in allele_sequences. "
            "Please verify the sequences CSV includes this allele."
        )

    def _build_mhc_tokens(self, mhc_name: str) -> list[int]:
        """Build MHC token sequence, supporting class II two-chain concatenation."""
        if "/" in mhc_name:
            chain_a, chain_b = [c.strip() for c in mhc_name.split("/", 1)]
            chain_a_seq = self._get_chain_sequence(chain_a)
            chain_b_seq = self._get_chain_sequence(chain_b)
            chain_a_tokens = self._tokenize_sequence(chain_a_seq, add_special_tokens=False)
            chain_b_tokens = self._tokenize_sequence(chain_b_seq, add_special_tokens=False)
            return chain_a_tokens + [self.chain_break_id] + chain_b_tokens

        if mhc_name in self.allele_sequences:
            mhc_seq = self.allele_sequences[mhc_name][:MIN_LEN]
            return self._tokenize_sequence(mhc_seq, add_special_tokens=False)

        alpha_key = f"{mhc_name} alpha"
        beta_key = f"{mhc_name} beta"
        if alpha_key in self.allele_sequences and beta_key in self.allele_sequences:
            alpha_seq = self._get_chain_sequence(alpha_key)
            beta_seq = self._get_chain_sequence(beta_key)
            alpha_tokens = self._tokenize_sequence(alpha_seq, add_special_tokens=False)
            beta_tokens = self._tokenize_sequence(beta_seq, add_special_tokens=False)
            return alpha_tokens + [self.chain_break_id] + beta_tokens

        raise KeyError(
            f"MHC '{mhc_name}' not found in allele_sequences. "
            "Provide matching sequences or use paired chain names."
        )

    def process(self, sample: dict, split: str) -> dict:
        pep_seq = sample["sequence"]
        mhc_name = sample["mhc"]

        mhc_tokens = self._build_mhc_tokens(mhc_name)

        # EL label: use detected column ('lable' or 'label'), with explicit None fallback
        raw_label = sample.get(self._label_col)
        if raw_label is None:
            raw_label = sample.get("label")
        label = float(raw_label) if raw_label is not None else 0.0

        # Tokenize peptide
        # Pad all peptides to same max length for batching
        max_len = self.max_epitope_len
        pep_tokens = self._tokenize_sequence(pep_seq, add_special_tokens = False)
        mhc_tokens = list(mhc_tokens)
        if len(mhc_tokens) > self.max_mhc_tokens:
            mhc_tokens = mhc_tokens[: self.max_mhc_tokens]
        else:
            mhc_tokens = mhc_tokens + [self.pad_id] * (self.max_mhc_tokens - len(mhc_tokens))

        pad_len = max_len - len(pep_seq)

        full_seq = (
        [self.cls_id]
        + mhc_tokens
        + [self.chain_break_id]
        + pep_tokens
        + [self.eos_id]
        + [self.pad_id] * pad_len
        )
        full_seq = torch.tensor(full_seq, dtype = torch.long)
        # Allele group index for metrics
        group_idx = self.group_map_inv.get(mhc_name, -1)

        result: dict = {
            "sequence_tokens": full_seq,
            "label": torch.tensor(label, dtype=torch.float),
            "groups": torch.tensor(group_idx, dtype=torch.long),
        }

        # Optional BA affinity (1-log50k values in [0, 1]; 0-placeholder when absent)
        if self._has_affinity:
            raw_aff = sample.get("affinity", "")
            if raw_aff and str(raw_aff).strip().lower() not in ("nan",):
                aff_val = float(raw_aff)
                result["affinity"] = torch.tensor(aff_val, dtype=torch.float)
                result["affinity_mask"] = torch.tensor(True)
            else:
                result["affinity"] = torch.tensor(0.0, dtype=torch.float)
                result["affinity_mask"] = torch.tensor(False)

        return result

    # ──────────────────────────────────────────────
    # DataModule interface
    # ──────────────────────────────────────────────
    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        self._train_view = DataView(self._train, self.process, "train")
        self._val_view = DataView(self._val, self.process, "val")

    def _get_ddp_rank_info(self) -> tuple[int, int]:
        """Return (rank, num_ranks) from the attached Trainer or torch.distributed."""
        # Prefer the Trainer's global_rank / world_size (set before train_dataloader is called)
        if self.trainer is not None:
            return self.trainer.global_rank, self.trainer.world_size
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                return torch.distributed.get_rank(), torch.distributed.get_world_size()
        except Exception:
            pass
        return 0, 1

    def train_dataloader(self):
        if self.balance_sampling:
            rank, num_ranks = self._get_ddp_rank_info()

            batch_sampler = BalancedBatchSampler(
                labels=self._train_labels,
                batch_size=self.batch_size,
                pos_frac_target=self.pos_frac_target,
                num_batches=self.steps_per_epoch,
                seed=42,
                rank=rank,
                num_ranks=num_ranks,
            )

            if rank == 0:
                print(
                    f"BalancedBatchSampler: {batch_sampler.num_batches} batches/epoch, "
                    f"local batch={batch_sampler.batch_size}/GPU × {num_ranks} GPUs "
                    f"= global {batch_sampler.global_batch_size}, "
                    f"n_pos={batch_sampler.n_pos}, n_neg={batch_sampler.n_neg} per global batch "
                    f"(target pos_frac={self.pos_frac_target:.2f})"
                )

            # batch_sampler already handles DDP sharding; tell Lightning not to
            # wrap the DataLoader with an extra DistributedSampler.
            return torch.utils.data.DataLoader(
                self._train_view,
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
            )
        return torch.utils.data.DataLoader(
            self._train_view,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )


    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self._val_view,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            )


# ──────────────────────────────────────────────────────────────────────────────
# Stage-2: Multi-Allele (MA) bag datasets + combined DataModule
# ──────────────────────────────────────────────────────────────────────────────

def _get_chain_sequence_standalone(
    chain_name: str,
    allele_sequences: OrderedDict[str, str],
) -> str:
    """Resolve a single MHC chain sequence by name (standalone version)."""
    if chain_name in allele_sequences:
        return allele_sequences[chain_name][:MIN_LEN]
    if not chain_name.startswith("HLA-"):
        prefixed = f"HLA-{chain_name}"
        if prefixed in allele_sequences:
            return allele_sequences[prefixed][:MIN_LEN]
    raise KeyError(
        f"Chain '{chain_name}' not found in allele_sequences."
    )


def _build_mhc_tokens_standalone(
    mhc_name: str,
    allele_sequences: OrderedDict[str, str],
    tokenizer: EsmSequenceTokenizer,
    chain_break_id: int,
) -> list[int]:
    """Build MHC token sequence, supporting class II two-chain concatenation (standalone)."""
    if "/" in mhc_name:
        chain_a, chain_b = [c.strip() for c in mhc_name.split("/", 1)]
        chain_a_seq = _get_chain_sequence_standalone(chain_a, allele_sequences)
        chain_b_seq = _get_chain_sequence_standalone(chain_b, allele_sequences)
        chain_a_tokens = tokenizer.encode(chain_a_seq, add_special_tokens=False)
        chain_b_tokens = tokenizer.encode(chain_b_seq, add_special_tokens=False)
        return chain_a_tokens + [chain_break_id] + chain_b_tokens

    if mhc_name in allele_sequences:
        mhc_seq = allele_sequences[mhc_name][:MIN_LEN]
        return tokenizer.encode(mhc_seq, add_special_tokens=False)

    alpha_key = f"{mhc_name} alpha"
    beta_key = f"{mhc_name} beta"
    if alpha_key in allele_sequences and beta_key in allele_sequences:
        alpha_seq = _get_chain_sequence_standalone(alpha_key, allele_sequences)
        beta_seq = _get_chain_sequence_standalone(beta_key, allele_sequences)
        alpha_tokens = tokenizer.encode(alpha_seq, add_special_tokens=False)
        beta_tokens = tokenizer.encode(beta_seq, add_special_tokens=False)
        return alpha_tokens + [chain_break_id] + beta_tokens

    raise KeyError(
        f"MHC '{mhc_name}' not found in allele_sequences."
    )


def _detect_two_chain(
    mhc_names: list[str],
    allele_sequences: OrderedDict[str, str],
) -> bool:
    """Detect whether MHC names require two-chain (class II) mode."""
    if any("/" in name for name in mhc_names):
        return True
    for name in mhc_names:
        if (
            f"{name} alpha" in allele_sequences
            and f"{name} beta" in allele_sequences
        ):
            return True
    return False


def _encode_pair(
    pep_seq: str,
    mhc_name: str,
    allele_sequences: OrderedDict[str, str],
    tokenizer: EsmSequenceTokenizer,
    cls_id: int,
    chain_break_id: int,
    eos_id: int,
    pad_id: int,
    max_epitope_len: int,
    max_mhc_tokens: int,
) -> torch.Tensor:
    """Encode a (peptide, MHC) pair into a fixed-length token tensor.

    Supports MHC class II two-chain alleles (alpha/beta or "<name> alpha"/"<name> beta").
    """
    pep_tokens = tokenizer.encode(pep_seq, add_special_tokens=False)
    mhc_tokens = _build_mhc_tokens_standalone(
        mhc_name, allele_sequences, tokenizer, chain_break_id,
    )
    # Truncate or pad MHC tokens to max_mhc_tokens
    if len(mhc_tokens) > max_mhc_tokens:
        mhc_tokens = mhc_tokens[:max_mhc_tokens]
    else:
        mhc_tokens = mhc_tokens + [pad_id] * (max_mhc_tokens - len(mhc_tokens))

    pad_len = max_epitope_len - len(pep_seq)
    full_seq = (
        [cls_id]
        + mhc_tokens
        + [chain_break_id]
        + pep_tokens
        + [eos_id]
        + [pad_id] * pad_len
    )
    return torch.tensor(full_seq, dtype=torch.long)


class BagDataset(torch.utils.data.Dataset):
    """
    Dataset that yields bag-shaped samples for MIL training.

    Each sample is a peptide with one or more candidate MHC alleles.
    For SA data (single allele), the bag has K=1.
    For MA data (multiple alleles), the bag has K = min(len(alleles), k_max).

    All bags are zero-padded to ``k_max`` candidates along the K dimension.

    SA records may optionally carry a binding-affinity label (``affinity``
    column).  When present the value is forwarded as ``affinity`` /
    ``affinity_mask`` keys in the returned dict so the BA head can be trained
    jointly.  MA records never carry affinity labels.

    Args:
        records: List of dicts with keys ``sequence``, ``mhc``, ``label``.
            For SA records ``mhc`` is a single allele name.
            For MA records ``mhc`` is a comma-separated list of allele names.
        allele_sequences: Ordered dict mapping allele name → pseudo-sequence.
        tokenizer: ESM C sequence tokenizer.
        k_max: Maximum number of candidates per bag (truncation/padding bound).
        min_epitope_len: Minimum peptide length (inclusive).
        max_epitope_len: Maximum peptide length (inclusive).
        is_sa: If True, treat each record as SA (K=1, single allele in ``mhc``).
    """

    def __init__(
        self,
        records: list[dict],
        allele_sequences: OrderedDict[str, str],
        tokenizer: EsmSequenceTokenizer,
        k_max: int,
        min_epitope_len: int = 8,
        max_epitope_len: int = 15,
        is_sa: bool = False,
    ):
        self.allele_sequences = allele_sequences
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id
        self.cls_id = tokenizer.cls_token_id
        self.eos_id = tokenizer.eos_token_id
        self.chain_break_id = tokenizer.chain_break_token_id
        self.k_max = k_max
        self.max_epitope_len = max_epitope_len
        self.is_sa = is_sa

        # Detect whether the source records carry an affinity column (SA only)
        self._has_affinity: bool = is_sa and bool(records and "affinity" in records[0])

        # Auto-detect two-chain mode for class II MHC
        all_mhc_names: list[str] = []
        for row in records:
            if is_sa:
                all_mhc_names.append(row["mhc"].strip())
            else:
                all_mhc_names.extend(a.strip() for a in row["mhc"].split(","))
        all_mhc_names = list(OrderedDict.fromkeys(all_mhc_names))
        use_two_chain = _detect_two_chain(all_mhc_names, allele_sequences)
        self.max_mhc_tokens = (2 * MIN_LEN + 1) if use_two_chain else MIN_LEN

        def _allele_known(name: str) -> bool:
            """Check if an allele name can be resolved in allele_sequences."""
            if name in allele_sequences:
                return True
            if "/" in name:
                parts = [c.strip() for c in name.split("/", 1)]
                return all(
                    c in allele_sequences or f"HLA-{c}" in allele_sequences
                    for c in parts
                )
            if f"{name} alpha" in allele_sequences and f"{name} beta" in allele_sequences:
                return True
            return False

        self.samples: list[dict] = []
        for row in records:
            pep = row["sequence"]
            if not (min_epitope_len <= len(pep) <= max_epitope_len):
                continue
            # Parse alleles: SA has a single name; MA has comma-separated names
            if is_sa:
                alleles_raw = [row["mhc"].strip()]
            else:
                alleles_raw = [a.strip() for a in row["mhc"].split(",")]
            # Keep only alleles present in allele_sequences
            alleles = [a for a in alleles_raw if _allele_known(a)]
            if not alleles:
                continue
            # Truncate to k_max
            alleles = alleles[:k_max]
            label = float(row.get("lable") if "lable" in row else row.get("label", 1.0))

            entry: dict = {"sequence": pep, "alleles": alleles, "label": label}

            # Forward affinity if present (SA only)
            if self._has_affinity:
                raw_aff = row.get("affinity", "")
                if raw_aff and str(raw_aff).strip().lower() not in ("", "nan"):
                    entry["affinity"] = float(raw_aff)
                    entry["has_affinity"] = True
                else:
                    entry["affinity"] = 0.0
                    entry["has_affinity"] = False

            self.samples.append(entry)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        pep_seq = sample["sequence"]
        alleles = sample["alleles"]
        label = sample["label"]
        k = len(alleles)

        # Build per-candidate token tensors: (K, L)
        candidate_tokens = []
        for allele in alleles:
            tokens = _encode_pair(
                pep_seq, allele,
                self.allele_sequences,
                self.tokenizer,
                self.cls_id, self.chain_break_id, self.eos_id, self.pad_id,
                self.max_epitope_len,
                self.max_mhc_tokens,
            )
            candidate_tokens.append(tokens)

        bag_tokens = torch.stack(candidate_tokens, dim=0)  # (K, L)
        K, L = bag_tokens.shape

        # Pad K dimension to k_max
        if K < self.k_max:
            padding = torch.full((self.k_max - K, L), self.pad_id, dtype=torch.long)
            bag_tokens = torch.cat([bag_tokens, padding], dim=0)  # (k_max, L)

        # Mask: True for valid (non-padded) candidates
        bag_mask = torch.zeros(self.k_max, dtype=torch.bool)
        bag_mask[:k] = True

        result = {
            "sequence_tokens": bag_tokens,          # (k_max, L)
            "bag_mask": bag_mask,                   # (k_max,)
            "label": torch.tensor(label, dtype=torch.float),
            "is_sa": torch.tensor(self.is_sa, dtype=torch.bool),
        }

        if self._has_affinity:
            result["affinity"] = torch.tensor(sample["affinity"], dtype=torch.float)
            result["affinity_mask"] = torch.tensor(sample["has_affinity"], dtype=torch.bool)

        return result


class CombinedBagDataset(torch.utils.data.Dataset):
    """
    Combines an SA ``BagDataset`` and an MA ``BagDataset`` into a single dataset.

    SA samples are repeated ``sa_repeat`` times to upsample them relative to MA.

    Args:
        sa_dataset: BagDataset built from SA records (is_sa=True, k_max=k_max).
        ma_dataset: BagDataset built from MA records (is_sa=False, k_max=k_max).
        sa_repeat: Number of times to repeat each SA sample (≥1).
    """

    def __init__(
        self,
        sa_dataset: BagDataset,
        ma_dataset: BagDataset,
        sa_repeat: int = 1,
    ):
        self.sa_dataset = sa_dataset
        self.ma_dataset = ma_dataset
        # Build flat index list: (source, original_index)
        sa_items = [("sa", i) for _ in range(max(1, sa_repeat)) for i in range(len(sa_dataset))]
        ma_items = [("ma", i) for i in range(len(ma_dataset))]
        self._items: list[tuple[str, int]] = sa_items + ma_items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict:
        source, i = self._items[idx]
        if source == "sa":
            return self.sa_dataset[i]
        return self.ma_dataset[i]


def bag_collate_fn(batch: list[dict]) -> dict:
    """
    Collate a list of bag samples into a padded batch.

    Returns a dict with:
        sequence_tokens : LongTensor  (B, K_max, L)
        bag_mask        : BoolTensor  (B, K_max)
        label           : FloatTensor (B,)
        is_sa           : BoolTensor  (B,)
        affinity        : FloatTensor (B,)   — only if any sample has affinity
        affinity_mask   : BoolTensor  (B,)   — only if any sample has affinity
    """
    result = {
        "sequence_tokens": torch.stack([s["sequence_tokens"] for s in batch]),
        "bag_mask": torch.stack([s["bag_mask"] for s in batch]),
        "label": torch.stack([s["label"] for s in batch]),
        "is_sa": torch.stack([s["is_sa"] for s in batch]),
    }
    # Include affinity fields only when at least one sample carries them
    if any("affinity" in s for s in batch):
        result["affinity"] = torch.stack([
            s.get("affinity", torch.tensor(0.0)) for s in batch
        ])
        result["affinity_mask"] = torch.stack([
            s.get("affinity_mask", torch.tensor(False)) for s in batch
        ])
    return result


class Stage2DataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for stage-2 combined SA + MA training.

    SA records are treated as bags with K=1 and upsampled ``sa_repeat`` times.
    MA records are bags with up to ``k_max`` candidate alleles.
    Training uses the ``bag_collate_fn`` so batches have shape (B, K_max, L).
    Validation uses the SA split only (standard per-allele AP metric).

    Args:
        sa_path: Path to SA CSV (columns: sequence, mhc, label[, affinity]).
        ma_path: Path to MA CSV (columns: sequence, mhc [comma-sep list], label).
        allele_sequences: Ordered dict mapping allele name → pseudo-sequence.
        batch_size: Batch size.
        num_workers: Number of DataLoader workers.
        pin_memory: Whether to pin CUDA memory.
        min_epitope_len: Minimum peptide length.
        max_epitope_len: Maximum peptide length.
        sa_repeat: SA upsampling factor (each SA sample repeated this many times).
        k_max: Maximum number of candidate alleles per bag.
        balance_sampling: If True, use :class:`BalancedBatchSampler` to keep
            approximately ``pos_frac_target`` SA positives per batch.  MA
            samples are added to every batch unchanged on top of the balanced
            SA draws.  Has no effect on validation.
        pos_frac_target: Target positive fraction for SA samples when
            ``balance_sampling=True`` (default 0.2).
    """

    def __init__(
        self,
        sa_path: str,
        ma_path: str,
        allele_sequences: OrderedDict[str, str],
        batch_size: int = 64,
        num_workers: int = 2,
        pin_memory: bool = True,
        min_epitope_len: int = 8,
        max_epitope_len: int = 15,
        sa_repeat: int = 1,
        k_max: int = 6,
        balance_sampling: bool = False,
        pos_frac_target: float = 0.2,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.min_epitope_len = min_epitope_len
        self.max_epitope_len = max_epitope_len
        self.sa_repeat = sa_repeat
        self.k_max = k_max
        self.balance_sampling = balance_sampling
        self.pos_frac_target = pos_frac_target

        self.tokenizer = EsmSequenceTokenizer()
        self.allele_sequences = allele_sequences

        # ── Load SA data ──
        with open(sa_path, "r") as f:
            sa_raw = list(csv.DictReader(f))

        sa_filtered = [
            s for s in sa_raw
            if min_epitope_len <= len(s["sequence"]) <= max_epitope_len
        ]
        self._sa_train, self._sa_val = train_test_split(
            sa_filtered, test_size=0.05, random_state=42
        )

        # ── Load MA data ──
        with open(ma_path, "r") as f:
            ma_raw = list(csv.DictReader(f))

        self._ma_train = [
            s for s in ma_raw
            if min_epitope_len <= len(s["sequence"]) <= max_epitope_len
        ]

        # ── Label column detection (handle 'lable' typo) ──
        _lbl_col = "lable" if self._sa_train and "lable" in self._sa_train[0] else "label"
        self._sa_train_labels: list[float] = [
            float(s.get(_lbl_col) or s.get("label") or 0.0)
            for s in self._sa_train
        ]

        n_pos = sum(1 for l in self._sa_train_labels if l > 0.5)
        n_neg = len(self._sa_train_labels) - n_pos
        pos_frac_real = n_pos / max(len(self._sa_train_labels), 1)
        print(f"Stage2 SA train: {len(self._sa_train)}, val: {len(self._sa_val)}")
        print(f"Stage2 MA train: {len(self._ma_train)}")
        print(f"Stage2 SA label dist: pos={n_pos}, neg={n_neg}, "
              f"pos_frac={pos_frac_real:.4f}")
        if balance_sampling:
            print(f"Stage2 balance_sampling enabled: target pos_frac={pos_frac_target:.2f}")

        # ── Allele group map (for SA validation metrics) ──
        # Collect unique MHC names from SA data for group mapping
        sa_mhc_names = list(OrderedDict.fromkeys(
            s["mhc"].strip() for s in sa_filtered
        ))
        use_two_chain = _detect_two_chain(sa_mhc_names, allele_sequences)
        if use_two_chain:
            self.group_map = OrderedDict((i, k) for i, k in enumerate(sa_mhc_names))
        elif allele_sequences:
            self.group_map = OrderedDict(
                (i, k) for i, k in enumerate(allele_sequences.keys())
            )
        else:
            self.group_map = OrderedDict((i, k) for i, k in enumerate(sa_mhc_names))
        self.group_map_inv = OrderedDict(
            (k, i) for i, k in self.group_map.items()
        )

    # ──────────────────────────────────────────────
    # DataModule interface
    # ──────────────────────────────────────────────
    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        common_kw = dict(
            allele_sequences=self.allele_sequences,
            tokenizer=self.tokenizer,
            k_max=self.k_max,
            min_epitope_len=self.min_epitope_len,
            max_epitope_len=self.max_epitope_len,
        )
        sa_train_ds = BagDataset(self._sa_train, is_sa=True, **common_kw)
        ma_train_ds = BagDataset(self._ma_train, is_sa=False, **common_kw)
        self._train_ds = CombinedBagDataset(sa_train_ds, ma_train_ds, sa_repeat=self.sa_repeat)

        # Validation: SA only, using SA process method (flat, with groups)
        self._val_ds = _SaValDataset(
            self._sa_val,
            allele_sequences=self.allele_sequences,
            tokenizer=self.tokenizer,
            group_map_inv=self.group_map_inv,
            min_epitope_len=self.min_epitope_len,
            max_epitope_len=self.max_epitope_len,
        )

    def _get_ddp_rank_info(self) -> tuple[int, int]:
        """Return (rank, num_ranks) from the attached Trainer or torch.distributed."""
        if self.trainer is not None:
            return self.trainer.global_rank, self.trainer.world_size
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                return torch.distributed.get_rank(), torch.distributed.get_world_size()
        except Exception:
            pass
        return 0, 1

    def train_dataloader(self):
        if self.balance_sampling:
            # Build a label list aligned with CombinedBagDataset's flat index.
            # CombinedBagDataset._items is [(source, orig_idx), ...]:
            #   SA entries → use sa_train_ds label; MA entries → placeholder 1.0
            combined_labels: list[float] = []
            sa_ds = self._train_ds.sa_dataset
            for source, i in self._train_ds._items:
                if source == "sa":
                    combined_labels.append(sa_ds.samples[i]["label"])
                else:
                    # MA samples are always treated as positives for sampling purposes
                    combined_labels.append(1.0)

            rank, num_ranks = self._get_ddp_rank_info()

            batch_sampler = BalancedBatchSampler(
                labels=combined_labels,
                batch_size=self.batch_size,
                pos_frac_target=self.pos_frac_target,
                seed=42,
                rank=rank,
                num_ranks=num_ranks,
            )
            if rank == 0:
                print(
                    f"Stage2 BalancedBatchSampler: {batch_sampler.num_batches} batches/epoch, "
                    f"local batch={batch_sampler.batch_size}/GPU × {num_ranks} GPUs "
                    f"= global {batch_sampler.global_batch_size}, "
                    f"n_pos={batch_sampler.n_pos}, n_neg={batch_sampler.n_neg} per global batch "
                    f"(target SA pos_frac={self.pos_frac_target:.2f})"
                )
            # batch_sampler already handles DDP sharding
            return torch.utils.data.DataLoader(
                self._train_ds,
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=bag_collate_fn,
            )
        return torch.utils.data.DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=bag_collate_fn,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )


class _SaValDataset(torch.utils.data.Dataset):
    """SA validation dataset that returns flat (non-bag) samples with group IDs."""

    def __init__(
        self,
        records: list[dict],
        allele_sequences: OrderedDict[str, str],
        tokenizer: EsmSequenceTokenizer,
        group_map_inv: OrderedDict[str, int],
        min_epitope_len: int = 8,
        max_epitope_len: int = 15,
    ):
        self.allele_sequences = allele_sequences
        self.tokenizer = tokenizer
        self.group_map_inv = group_map_inv
        self.max_epitope_len = max_epitope_len
        self.pad_id = tokenizer.pad_token_id
        self.cls_id = tokenizer.cls_token_id
        self.eos_id = tokenizer.eos_token_id
        self.chain_break_id = tokenizer.chain_break_token_id

        # Auto-detect two-chain mode
        all_mhc = list(OrderedDict.fromkeys(r["mhc"].strip() for r in records))
        use_two_chain = _detect_two_chain(all_mhc, allele_sequences)
        self.max_mhc_tokens = (2 * MIN_LEN + 1) if use_two_chain else MIN_LEN

        def _allele_known(name: str) -> bool:
            if name in allele_sequences:
                return True
            if "/" in name:
                parts = [c.strip() for c in name.split("/", 1)]
                return all(
                    c in allele_sequences or f"HLA-{c}" in allele_sequences
                    for c in parts
                )
            if f"{name} alpha" in allele_sequences and f"{name} beta" in allele_sequences:
                return True
            return False

        self.samples = [
            r for r in records
            if (
                min_epitope_len <= len(r["sequence"]) <= max_epitope_len
                and _allele_known(r["mhc"].strip())
            )
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        row = self.samples[idx]
        pep_seq = row["sequence"]
        mhc_name = row["mhc"].strip()
        # Support 'lable' spelling (user convention) with 'label' fallback
        label = float(row.get("lable") if "lable" in row else row["label"])

        tokens = _encode_pair(
            pep_seq, mhc_name,
            self.allele_sequences,
            self.tokenizer,
            self.cls_id, self.chain_break_id, self.eos_id, self.pad_id,
            self.max_epitope_len,
            self.max_mhc_tokens,
        )
        group_idx = self.group_map_inv.get(mhc_name, -1)
        return {
            "sequence_tokens": tokens,
            "label": torch.tensor(label, dtype=torch.float),
            "groups": torch.tensor(group_idx, dtype=torch.long),
        }
