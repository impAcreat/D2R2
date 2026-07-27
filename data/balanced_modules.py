from __future__ import annotations

import logging
import math
from collections import Counter

import torch
from torch.utils.data import BatchSampler, DataLoader, WeightedRandomSampler

from d2r2.data.modules import AnnDataLitModule


log = logging.getLogger(__name__)


class PerturbationBalancedAnnDataLitModule(AnnDataLitModule):
    """AnnData module with moderate inverse-frequency perturbation sampling."""

    def __init__(
        self,
        perturbation_balance_root: float = 2.0,
        **kwargs,
    ) -> None:
        if perturbation_balance_root <= 0:
            raise ValueError("perturbation_balance_root must be positive")
        self.perturbation_balance_root = perturbation_balance_root
        self.balance_seed = int(kwargs.get("seed", 0))
        super().__init__(**kwargs)

    def train_dataloader(self) -> DataLoader:
        if not self.batch_sample:
            raise ValueError(
                "Perturbation-balanced sampling requires data.batch_sample=True"
            )

        perturbation_keys = [
            tuple(sorted(perturbations))
            for perturbations in self.train_dataset.perturbations
        ]
        counts = Counter(perturbation_keys)
        weights = torch.tensor(
            [
                counts[key] ** (-1.0 / self.perturbation_balance_root)
                for key in perturbation_keys
            ],
            dtype=torch.double,
        )

        trainer = getattr(self, "trainer", None)
        world_size = max(1, getattr(trainer, "world_size", 1))
        global_rank = getattr(trainer, "global_rank", 0)
        samples_per_rank = math.ceil(len(self.train_dataset) / world_size)

        generator = torch.Generator()
        generator.manual_seed(self.balance_seed + int(global_rank))
        sampler = WeightedRandomSampler(
            weights,
            num_samples=samples_per_rank,
            replacement=True,
            generator=generator,
        )
        batch_sampler = BatchSampler(
            sampler,
            batch_size=self.batch_size,
            drop_last=False,
        )

        if global_rank == 0:
            log.info(
                "Perturbation-balanced sampling: %d conditions, "
                "root=%.3f, samples_per_rank=%d",
                len(counts),
                self.perturbation_balance_root,
                samples_per_rank,
            )

        return DataLoader(
            self.train_dataset,
            sampler=batch_sampler,
            num_workers=self.num_workers,
            collate_fn=self.example_collate_fn,
        )
