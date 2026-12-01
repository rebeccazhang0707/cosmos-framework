# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Deterministic, instruction-stratified holdout for ARX LeRobot episodes."""

from collections import defaultdict
from hashlib import sha256


def split_arx_episodes(episodes: list[dict], *, task: str, val_fraction: float, seed: int):
    """Split the eligible episodes of one task before indexing any clip windows."""
    if not 0 < val_fraction < 1:
        raise ValueError("ARX validation fraction must be between 0 and 1")

    by_instruction = defaultdict(list)
    for episode in episodes:
        by_instruction[tuple(sorted(episode["tasks"]))].append(episode["episode_index"])

    val_ids = set()
    for episode_ids in by_instruction.values():
        # Keep each instruction represented in train and val when there are at least two episodes.
        count = min(len(episode_ids) - 1, max(1, round(val_fraction * len(episode_ids))))
        ranked_ids = sorted(episode_ids, key=lambda index: sha256(f"{seed}:{task}:{index}".encode()).digest())
        val_ids.update(ranked_ids[:count])

    train, val = [], []
    for episode in episodes:
        destination = val if episode["episode_index"] in val_ids else train
        destination.append(episode)
    return train, val
