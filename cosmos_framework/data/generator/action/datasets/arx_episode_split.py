# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Deterministic whole-episode holdouts, stratified by instruction."""

import hashlib
import math
from collections import defaultdict


def split_arx_episodes(episodes, *, task: str, val_fraction: float, seed: int):
    """Keep singleton instruction groups in training; split larger groups.

    The hash key preserves the original ARX split membership.
    Membership is independent of metadata row order. Each group retains at
    least one training episode, and the returned lists preserve input order.
    """
    if not math.isfinite(val_fraction) or not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be finite and between 0 and 1")
    groups = defaultdict(list)
    seen = set()
    for episode in episodes:
        index = int(episode["episode_index"])
        if index in seen:
            raise ValueError(f"Duplicate episode_index: {index}")
        seen.add(index)
        instructions = tuple(sorted(episode.get("tasks", [])))
        groups[instructions].append(index)

    held_out = set()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        count = min(len(indices) - 1, max(1, round(len(indices) * val_fraction)))
        ordered = sorted(
            indices,
            key=lambda index: hashlib.sha256(f"{seed}:{task}:{index}".encode()).digest(),
        )
        held_out.update(ordered[:count])
    return (
        [episode for episode in episodes if int(episode["episode_index"]) not in held_out],
        [episode for episode in episodes if int(episode["episode_index"]) in held_out],
    )
