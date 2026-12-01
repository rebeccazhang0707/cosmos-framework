# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Report held-out ARX losses and save open-loop action comparisons."""

import json
import zlib
from pathlib import Path

import torch
import torch.distributed as dist

from cosmos_framework.utils import log, misc
from cosmos_framework.utils.callback import Callback

_JOINTS = ("waist", "shoulder", "elbow", "forearm roll", "wrist angle", "wrist rotate", "gripper")


def _save_action_plot(path: Path, predicted: torch.Tensor, target: torch.Tensor, *, fps: int, title: str):
    from matplotlib.figure import Figure

    if predicted.shape != target.shape or target.ndim != 2 or target.shape[1] != 2 * len(_JOINTS):
        raise ValueError(f"Expected matching T×14 ARX actions, got {predicted.shape} and {target.shape}")

    seconds = torch.arange(target.shape[0]).numpy() / fps
    figure = Figure(figsize=(10, 13), layout="constrained")
    axes = figure.subplots(len(_JOINTS), 2, sharex=True)
    for arm, side in enumerate(("Left", "Right")):
        for joint, name in enumerate(_JOINTS):
            axis = axes[joint, arm]
            channel = arm * len(_JOINTS) + joint
            axis.plot(seconds, target[:, channel].numpy(), label="GT", color="0.25", linewidth=1.6)
            axis.plot(seconds, predicted[:, channel].numpy(), label="WAM prediction", color="tab:blue", linestyle="--")
            axis.set_title(f"{side} {name}", fontsize=10)
            axis.set_ylabel("ARX units" if name == "gripper" else "rad")
            axis.grid(alpha=0.2)
    axes[0, 0].legend(loc="best")
    figure.supxlabel("Time from first observation (s)")
    figure.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)


class ARXValidationMetrics(Callback):
    def __init__(self, action_stats_path: str, action_plot_steps: int = 0, action_plot_shift: float = 10.0):
        super().__init__()
        self.action_stats_path = action_stats_path
        self.action_plot_steps = action_plot_steps
        self.action_plot_shift = action_plot_shift

    def on_validation_start(self, model, dataloader_val, iteration=0):
        self.totals = torch.zeros(4, device="cuda")
        self.validation_loader = dataloader_val

    def on_validation_step_end(self, model, data_batch, output_batch, loss, iteration=0):
        self.totals[:3] += torch.stack(
            [loss, output_batch["flow_matching_loss_action"], output_batch["flow_matching_loss_vision"]]
        ).float()
        self.totals[3] += 1  # One clip per rank and step.

    def on_validation_end(self, model, iteration=0):
        if dist.is_initialized():
            dist.all_reduce(self.totals, op=dist.ReduceOp.SUM)
        total, action, vision, count = self.totals.tolist()
        if count:
            log.info(
                f"ARX validation at step {iteration} ({int(count)} clips): "
                f"loss={total / count:.6f}, action={action / count:.6f}, vision={vision / count:.6f}"
            )
            if self.action_plot_steps > 0:
                self._save_action_comparisons(model, iteration)

    def _save_action_comparisons(self, model, iteration: int):
        loader = self.validation_loader
        indices = loader.dataset.action_plot_indices
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        # Every rank must make the same number of sampler calls for FSDP collectives.
        slots = ((len(indices) + world_size - 1) // world_size) * world_size
        out_dir = Path(self.config.job.path_local) / "validation_action_curves" / f"step_{iteration:09d}"
        for slot in range(rank, slots, world_size):
            sample = loader.dataset[indices[slot % len(indices)]]
            task, episode = sample["__key__"].split("/", maxsplit=1)
            target = sample.pop("action_raw")
            fps = int(sample["conditioning_fps"])
            # Give the sampler the first frame and shape placeholders for its targets.
            sample["video"][:, 1:] = 0
            sample["action"] = torch.zeros_like(sample["action"])
            plan = sample["sequence_plan"]
            if plan.condition_frame_indexes_vision != [0] or plan.condition_frame_indexes_action:
                raise ValueError("ARX action plots require first-frame-only WAM conditioning")
            batch = misc.to(loader.collate_fn([sample]), device=model.tensor_kwargs["device"])
            prediction = model.generate_samples_from_batch(
                batch,
                seed=[zlib.crc32(sample["__key__"].encode())],
                guidance=1.0,
                num_steps=self.action_plot_steps,
                shift=self.action_plot_shift,
            )["action"][0]
            if slot < len(indices):
                # ARX's ActionProcessingRecord unpads the action but leaves it in LimX normalized space.
                stats = json.loads(Path(self.action_stats_path).read_text())["robodojo_arx_x5"]["action"]
                q01, q99 = (torch.tensor(stats[key], dtype=torch.float32) for key in ("q01", "q99"))
                curves = (torch.stack([prediction.detach().float().cpu(), target.float()]) + 1.0) * 0.5
                curves = curves * (q99 - q01 + 1e-6) + q01
                curves[..., [6, 13]] *= 5.0  # LimX normalized gripper scale back to the native ARX scale.
                path = out_dir / task / f"episode_{episode}.png"
                _save_action_plot(path, *curves, fps=fps, title=f"{task} · episode {episode} · step {iteration:,}")
        log.info(f"ARX open-loop action curves at step {iteration}: {out_dir}")
