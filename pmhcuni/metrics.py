"""
Group-level Average Precision metric.

Re-implemented standalone — no dependency on the original pmhcuni package.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from typing import Optional

import torch
import numpy as np
from sklearn.metrics import average_precision_score


class GroupAveragePrecision:
    """
    Compute per-group (e.g., per-allele) average precision
    and return all group scores.
    """

    def __init__(self, groups: Optional[OrderedDict[int, str]] = None):
        self.groups = groups or OrderedDict()
        self.reset()

    def reset(self) -> None:
        self._preds: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []
        self._groups: list[torch.Tensor] = []

    def __call__(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        groups: torch.Tensor,
    ) -> None:
        # Ensure dtype is numpy-compatible even under bf16 mixed precision.
        self._preds.append(preds.detach().float().cpu())
        self._targets.append(targets.detach().long().cpu())
        self._groups.append(groups.detach().long().cpu())

    def compute(self) -> OrderedDict[str, float]:
        all_preds = torch.cat(self._preds).numpy()
        all_targets = torch.cat(self._targets).numpy()
        all_groups = torch.cat(self._groups).numpy()

        results: OrderedDict[str, float] = OrderedDict()

        # Gather per group
        group_data: dict[int, tuple[list, list]] = defaultdict(lambda: ([], []))
        for pred, target, group in zip(all_preds, all_targets, all_groups):
            gid = int(group)
            if gid < 0:
                continue
            group_data[gid][0].append(pred)
            group_data[gid][1].append(target)

        for gid, name in self.groups.items():
            if gid not in group_data:
                continue
            preds_g = np.array(group_data[gid][0])
            targets_g = np.array(group_data[gid][1])
            # Need both positive and negative examples
            if len(np.unique(targets_g)) < 2:
                continue
            ap = average_precision_score(targets_g, preds_g)
            results[name] = float(ap)

        return results
