from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterator, Iterable, List

from torch.utils.data import Sampler


class PKBatchSampler(Sampler[List[int]]):

    def __init__(self, labels: Iterable[int], p: int, k: int, batches_per_epoch: int, seed: int):
        self.labels = [int(x) for x in labels]
        self.p = p
        self.k = k
        self.batches_per_epoch = batches_per_epoch
        self.seed = seed

        label_to_indices = defaultdict(list)
        for index, label in enumerate(self.labels):
            label_to_indices[label].append(index)
        self.label_to_indices = {label: indices for label, indices in label_to_indices.items() if len(indices) >= 3}
        self.eligible_labels = sorted(self.label_to_indices.keys())


    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed)
        for _ in range(self.batches_per_epoch):
            chosen_labels = rng.sample(self.eligible_labels, self.p)
            batch: List[int] = []
            for label in chosen_labels:
                indices = self.label_to_indices[label]
                replace = len(indices) < self.k
                if replace: batch.extend(rng.choices(indices, k=self.k))
                else: batch.extend(rng.sample(indices, self.k))
            rng.shuffle(batch)
            yield batch
        self.seed += 1

    def __len__(self) -> int:
        return self.batches_per_epoch
