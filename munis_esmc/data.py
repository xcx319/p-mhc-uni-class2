"""
Dataset and DataModule for peptide-MHC eluted ligand prediction.

Uses the ESM C tokenizer (EsmSequenceTokenizer) from evolutionaryscale/esm.
"""

from __future__ import annotations

import csv
from typing import Any, Callable, List
from collections import OrderedDict

import torch
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split

from esm.tokenization import EsmSequenceTokenizer


# ──────────────────────────────────────────────────
# HLA pseudo-sequence definitions (minimal example)
# In practice, import from your own allele sequence file.
# ──────────────────────────────────────────────────
MIN_LEN = 180  # pseudo-sequence truncation length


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


class MunisESMCDataset(pl.LightningDataModule):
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
    ):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.min_epitope_len = min_epitope_len
        self.max_epitope_len = max_epitope_len

        # ── Tokenizer from ESM C ──
        self.tokenizer = EsmSequenceTokenizer()
        self.pad_id = self.tokenizer.pad_token_id
        self.cls_id = self.tokenizer.cls_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.mask_id = self.tokenizer.mask_token_id
        self.chain_break_id = self.tokenizer.chain_break_token_id

        # ── Allele info ──
        self.allele_sequences = allele_sequences
        self.group_map = OrderedDict(
            (i, k) for i, k in enumerate(allele_sequences.keys())
        )
        self.group_map_inv = OrderedDict(
            (k, i) for i, k in self.group_map.items()
        )

        # ── Load & filter data ──
        with open(path, "r") as f:
            raw = list(csv.DictReader(f))

        raw = [
            s for s in raw
            if min_epitope_len <= len(s["sequence"]) <= max_epitope_len
        ]

        self._train, self._val = train_test_split(
            raw, test_size=0.05, random_state=42
        )
        self._test: list = []

        print(f"Train length: {len(self._train)}")
        print(f"Val length:   {len(self._val)}")

    # ──────────────────────────────────────────────
    # Processing
    # ──────────────────────────────────────────────
    def _tokenize_sequence(self, seq: str, add_special_tokens: bool = True) -> torch.Tensor:
        """Tokenize a single sequence with BOS/EOS using the ESM C tokenizer."""
        encoded = self.tokenizer.encode(seq, add_special_tokens = add_special_tokens)
        return encoded

    def process(self, sample: dict, split: str) -> dict:
        pep_seq = sample["sequence"]
        mhc_name = sample["mhc"]
        #print(self.allele_sequences)
        mhc_seq = self.allele_sequences[mhc_name][:MIN_LEN]
        
        label = float(sample["label"])

        # Tokenize peptide
        # Pad all peptides to same max length for batching
        max_len = self.max_epitope_len
        # Tokenizer adds BOS + seq + EOS, so total length = max_len + 2
        pep_tokens = self._tokenize_sequence(pep_seq, add_special_tokens = False)
        mhc_tokens = self._tokenize_sequence(mhc_seq, add_special_tokens = False)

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

        return {
            "sequence_tokens": full_seq,
            "label": torch.tensor(label, dtype=torch.float),
            "groups": torch.tensor(group_idx, dtype=torch.long),
        }

    # ──────────────────────────────────────────────
    # DataModule interface
    # ──────────────────────────────────────────────
    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        self._train_view = DataView(self._train, self.process, "train")
        self._val_view = DataView(self._val, self.process, "val")

    def train_dataloader(self):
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
