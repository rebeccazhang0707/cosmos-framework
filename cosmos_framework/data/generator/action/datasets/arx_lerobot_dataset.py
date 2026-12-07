# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""ARX LeRobot v3 demonstrations in the LimX RoboDojo action-policy layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms import ColorJitter, RandomCrop, Resize

from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    ActionIterableShuffleDataset,
    ActionSFTDataset,
)
from cosmos_framework.data.generator.action.datasets.arx_episode_split import split_arx_episodes
from cosmos_framework.data.generator.action.utils.transforms import ActionTransformPipeline
from cosmos_framework.data.generator.action.utils.viewpoint_utils import compose_multiview
from cosmos_framework.utils import log

_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ARXSplit = Literal["full", "train", "val"]


class ARXLeRobotDataset(Dataset):
    """Index valid within-episode windows for one task directory."""

    def __init__(
        self,
        root: Path,
        *,
        domain_id: int,
        fps: int,
        chunk_length: int,
        action_stats: dict,
        split: ARXSplit = "full",
        val_fraction: float = 0.05,
        split_seed: int = 42,
    ):
        self.root = root
        self.domain_id = domain_id
        self.fps = fps
        self.chunk_length = chunk_length
        self.split = split
        self.info = json.loads((root / "meta/info.json").read_text())
        native_fps = int(self.info["fps"])
        if fps <= 0 or native_fps % fps or chunk_length <= 0 or chunk_length % 4:
            raise ValueError("ARX FPS must divide native FPS and chunk length must be a positive multiple of 4")
        self.stride = native_fps // fps
        if self.info["features"]["action.joints"]["shape"] != [14]:
            raise ValueError(f"Expected 14-D ARX joint actions under {root}")
        self.crop_resize = Resize((192, 256), antialias=True)
        self.color_jitter = ColorJitter(brightness=(0.7, 1.3), contrast=(0.6, 1.4), saturation=(0.5, 1.5), hue=0.08)
        self.q01 = torch.tensor(action_stats["q01"], dtype=torch.float32)
        self.q99 = torch.tensor(action_stats["q99"], dtype=torch.float32)
        if self.q01.shape != (14,) or self.q99.shape != (14,) or not torch.all(self.q99 > self.q01):
            raise ValueError("Expected 14 valid pairs of LimX action quantiles")

        tasks = pq.read_table(root / "meta/tasks.parquet").to_pandas()
        self.captions = dict(zip(tasks["task_index"], tasks["task"] if "task" in tasks else tasks.index, strict=True))
        episodes = [
            episode
            for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))
            for episode in pq.read_table(path).to_pylist()
            if episode["length"] > chunk_length * self.stride
        ]
        if split == "full":
            self.episodes = episodes
        else:
            if split not in ("train", "val"):
                raise ValueError(f"Unknown ARX split: {split!r}")
            train, val = split_arx_episodes(episodes, task=root.name, val_fraction=val_fraction, seed=split_seed)
            self.episodes = train if split == "train" else val
            log.info(f"ARX {root.name} {split}: {len(self.episodes)}/{len(episodes)} eligible episodes")
        if not self.episodes:
            raise ValueError(f"No complete ARX clips in split {split!r} under {root}")

        # The export is indexed globally across data shards. Preserve that index so
        # each episode's dataset_from_index still names its first observation.
        shards = [
            pq.read_table(path, columns=["index", "timestamp", "task_index", "action.joints"])
            for path in sorted((root / "data").glob("chunk-*/file-*.parquet"))
        ]
        indices = np.concatenate([s["index"].to_numpy() for s in shards])
        if not np.array_equal(indices, np.arange(len(indices))):
            raise ValueError(f"ARX data shards are not in global frame-index order under {root}")
        self.timestamps = np.concatenate([s["timestamp"].to_numpy() for s in shards])
        self.task_ids = np.concatenate([s["task_index"].to_numpy() for s in shards])
        self.actions = np.concatenate(
            [s["action.joints"].combine_chunks().flatten().to_numpy().reshape(-1, 14) for s in shards], axis=0
        )
        counts = [(episode["length"] - 1) // self.stride + 1 - chunk_length for episode in self.episodes]
        self.ends = np.arange(1, len(counts) + 1) if split == "val" else np.cumsum(counts, dtype=np.int64)
        # Validation scores one fixed clip per held-out episode.
        self.val_offsets = [(count - 1) // 2 for count in counts] if split == "val" else []

    def __len__(self) -> int:
        return int(self.ends[-1])

    def get_shuffle_blocks(self):
        starts = np.r_[0, self.ends[:-1]]
        return [(int(start), int(end - start)) for start, end in zip(starts, self.ends, strict=True)]

    def __getitem__(self, index: int) -> dict:
        from lerobot.datasets.video_utils import decode_video_frames_torchcodec

        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = int(np.searchsorted(self.ends, index, side="right"))
        episode = self.episodes[episode_index]
        block_start = 0 if episode_index == 0 else int(self.ends[episode_index - 1])
        offset = self.val_offsets[episode_index] if self.split == "val" else index - block_start
        start = int(episode["dataset_from_index"]) + offset * self.stride
        rows = start + np.arange(self.chunk_length + 1) * self.stride
        timestamps = self.timestamps[rows].astype(np.float64)

        views = []
        for camera in _CAMERAS:
            key = f"observation.images.{camera}"
            prefix = f"videos/{key}/"
            path = self.root / self.info["video_path"].format(
                video_key=key, chunk_index=episode[prefix + "chunk_index"], file_index=episode[prefix + "file_index"]
            )
            frames = decode_video_frames_torchcodec(
                path, (timestamps + episode[prefix + "from_timestamp"]).tolist(), tolerance_s=1e-4
            )
            views.append(F.interpolate(frames, size=(192, 256), mode="bilinear", align_corners=False))
        if self.split != "val":
            # FluxVLA samples one square crop and one color transform per clip.
            crop_size = round((192 * 256 * np.random.uniform(0.95, 1.0)) ** 0.5)
            stacked = torch.cat(views)
            cropped = RandomCrop((min(192, crop_size), min(256, crop_size)))(stacked)
            views = self.color_jitter(self.crop_resize(cropped)).split(self.chunk_length + 1)
        # Place the head above both wrists and reflect-pad the bottom edge.
        video = F.pad(compose_multiview(*views), (0, 0, 0, 32), mode="reflect")
        video = (video * 255).round().clamp_(0, 255).to(torch.uint8).permute(1, 0, 2, 3).contiguous()

        # Each action is the command following its same-row observation. The final
        # video frame supplies the last target observation and has no outgoing action.
        action = torch.from_numpy(self.actions[rows[:-1]])
        action[:, [6, 13]] /= 5.0  # ARX native [0,5] to RoboDojo [0,1]. Zero closes.
        sample = {
            "video": video,
            "action": 2.0 * (action - self.q01) / (self.q99 - self.q01 + 1e-6) - 1.0,
            "ai_caption": str(self.captions[self.task_ids[start]]),
            "conditioning_fps": torch.tensor(self.fps, dtype=torch.long),
            "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
            "mode": "wam",
            "viewpoint": "concat_view",
        }
        if self.split == "val":
            sample["__key__"] = f"{self.root.name}/{episode['episode_index']}"
        return sample


class ARXTaskDataset(ConcatDataset):
    """Expose per-episode blocks across the four independent LeRobot indices."""

    def get_shuffle_blocks(self):
        return [
            (offset + start, count)
            for offset, dataset in zip([0, *self.cumulative_sizes[:-1]], self.datasets, strict=True)
            for start, count in dataset.get_shuffle_blocks()
        ]


class ARXValidationDataset(ActionSFTDataset):
    @property
    def action_plot_indices(self) -> list[int]:
        """Select the same held-out episode in each task at every checkpoint."""
        ends = self._dataset.cumulative_sizes
        return [(start + end) // 2 for start, end in zip([0, *ends[:-1]], ends, strict=True)]


def get_arx_limx_sft_dataset(
    *,
    root: str,
    tasks: list[str],
    action_stats_path: str,
    tokenizer_config: dict | None = None,
    domain_id: int = 31,
    fps: int = 25,
    chunk_length: int = 32,
    max_action_dim: int = 64,
    iterable_shuffle: bool = True,
    episode_shuffle_seed: int = 42,
    split: ARXSplit = "full",
    val_fraction: float = 0.05,
    split_seed: int = 42,
):
    """Load the four local tasks with the released LimX action statistics."""
    from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import _patch_decoder_cache
    from cosmos_framework.utils.generator.torchcodec_dependencies import load_torchcodec

    load_torchcodec()
    _patch_decoder_cache(max_size=12)
    stats = json.loads(Path(action_stats_path).read_text())["robodojo_arx_x5"]["action"]
    dataset = ARXTaskDataset(
        [
            ARXLeRobotDataset(
                Path(root) / task,
                domain_id=domain_id,
                fps=fps,
                chunk_length=chunk_length,
                action_stats=stats,
                split=split,
                val_fraction=val_fraction,
                split_seed=split_seed,
            )
            for task in tasks
        ]
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=0.0 if split == "val" else 0.1,
        max_action_dim=max_action_dim,
        append_viewpoint_info=False,
        format_prompt_as_json=True,
        format_prompt_float_seconds=True,
    )
    if split == "val":
        return ARXValidationDataset(dataset, transform, resolution="256")
    sft = ActionSFTDataset(dataset, transform, resolution="256")
    return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed) if iterable_shuffle else sft


def _collate_arx_validation(batch):
    from cosmos_framework.data.generator.joint_dataloader import custom_collate_fn

    data = custom_collate_fn(batch)
    # The training packer groups text tensors by sample and then caption.
    data["text_token_ids"] = [[tokens] for tokens in data["text_token_ids"]]
    return data


def get_arx_validation_dataloader(*, dataset, enabled: bool, num_workers: int = 0):
    """Build a restartable loader with the same number of forward passes on every rank."""
    if not enabled:
        return None

    from cosmos_framework.utils.lazy_config import instantiate

    validation_dataset = instantiate(dataset, split="val", iterable_shuffle=False)
    sampler = DistributedSampler(validation_dataset, shuffle=True, seed=42, drop_last=True)
    if not len(sampler):
        raise ValueError("ARX validation requires at least one held-out episode per rank")
    log.info(f"ARX validation uses {sampler.total_size}/{len(validation_dataset)} clips per pass")
    return DataLoader(
        validation_dataset,
        batch_size=1,
        sampler=sampler,
        collate_fn=_collate_arx_validation,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(42),
    )
