# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Inference-time RTC guidance for flow policies; no training imports.

Uses the Jacobian guidance and soft mask from Physical Intelligence's RTC:
https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py

Cosmos uses noise time sigma (1=noise, 0=clean), opposite to the reference's
time t. Thus x_clean = x_sigma - sigma*v_sigma and guidance SUBTRACTS from
v_sigma. This module does not implement an asynchronous robot action queue.
"""

import math
from dataclasses import dataclass

import torch


class FlowEulerScheduler:
    """Explicit flow Euler on an existing scheduler's exact time grid.

    Cosmos integrates decreasing noise time: x_next = x + delta_sigma * v.
    Reusing both sigmas and model timesteps isolates the solver change from
    timestep shifting and timestep quantization. Updates accumulate in FP32.
    """

    def __init__(self, schedule):
        self.sigmas = schedule.sigmas.detach().clone()
        self.timesteps = schedule.timesteps.detach().clone()
        if len(self.sigmas) != len(self.timesteps) + 1:
            raise ValueError("Euler needs one terminal sigma beyond the model timesteps")
        if not torch.isfinite(self.sigmas).all() or not torch.all(self.sigmas[1:] < self.sigmas[:-1]):
            raise ValueError("Euler requires finite, strictly decreasing sigmas")
        self.step_index = 0

    def step(self, *, model_output, timestep, sample, return_dict=False):
        if return_dict:
            raise ValueError("FlowEulerScheduler returns a one-element tuple")
        index = self.step_index
        if index >= len(self.timesteps) or float(timestep) != float(self.timesteps[index]):
            raise ValueError("Euler steps must consume the time grid in order")
        delta = (self.sigmas[index + 1] - self.sigmas[index]).to(device=sample.device, dtype=torch.float32)
        result = sample.float() + delta * model_output.float()
        self.step_index += 1
        return (result.to(sample.dtype),)


@dataclass(frozen=True)
class RTCConfig:
    execution_horizon: int = 16
    overlap_horizon: int = 16
    inference_delay: int = 0
    max_guidance_weight: float = 5.0
    schedule: str = "exp"
    use_vjp: bool = True

    def __post_init__(self):
        if self.execution_horizon <= 0 or self.overlap_horizon < 0:
            raise ValueError("Invalid RTC horizons")
        if not 0 <= self.inference_delay <= self.overlap_horizon:
            raise ValueError("Delay must fit the available overlap")
        if not math.isfinite(self.max_guidance_weight) or self.max_guidance_weight < 0:
            raise ValueError("Guidance weight must be finite and nonnegative")
        if self.schedule not in {"exp", "linear", "ones", "zeros"}:
            raise ValueError("Unknown prefix schedule")


def prefix_weights(start, end, total, schedule="exp", *, device=None):
    """Official RTC mask, including soft guidance when delay/start is zero."""
    if not 0 <= start <= end <= total:
        raise ValueError("Expected 0 <= start <= end <= total")
    index = torch.arange(total, device=device, dtype=torch.float32)
    if schedule in {"linear", "exp"}:
        weights = ((start - 1 - index) / (end - start + 1) + 1).clamp(0, 1)
        if schedule == "exp":
            weights = weights * torch.expm1(weights) / math.expm1(1)
    elif schedule == "ones":
        weights = torch.ones_like(index)
    elif schedule == "zeros":
        weights = (index < start).float()
    else:
        raise ValueError(f"Unknown prefix schedule: {schedule}")
    return torch.where(index < end, weights, 0)


def corrected_velocity(x, velocity_fn, target, weights, sigma, max_weight, *, raw_dim, use_vjp=True):
    """RTC VJP of the clean estimate; target and x are in normalized space.

    The identity-Jacobian approximation is available only as an explicit
    option. The default differentiates through the complete velocity model.
    Only the valid action dimensions contribute to the guidance objective.
    """
    sigma = float(sigma)
    if not 0 < sigma < 1:
        raise ValueError("Guidance requires 0 < sigma < 1")
    if target.shape != x.shape or weights.shape != (x.shape[1],):
        raise ValueError("RTC target/mask shape mismatch")
    if not 0 < raw_dim <= x.shape[-1]:
        raise ValueError("Invalid raw action dimension")
    if max_weight == 0:
        return velocity_fn(x)
    # Reference: ((t^2 + (1-t)^2)/(1-t)^2) * (1-t)/t, t=1-sigma.
    gain = min(((1 - sigma) ** 2 + sigma**2) / (sigma * (1 - sigma)), max_weight)
    with torch.enable_grad() if use_vjp else torch.no_grad():
        x_grad = x.detach().requires_grad_(use_vjp)
        velocity = velocity_fn(x_grad)
        clean = x_grad.float() - sigma * velocity.float()
        error = (target.detach().float() - clean).detach() * weights[None, :, None]
        error[..., raw_dim:] = 0
        correction = torch.autograd.grad(clean, x_grad, grad_outputs=error)[0] if use_vjp else error
    correction = correction.detach().float()
    correction[..., raw_dim:] = 0
    result = velocity.detach().float() - gain * correction
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite RTC velocity")
    return result.to(x.dtype)


class Cosmos3RTC:
    """Attach action RTC guidance with UniPC or Euler to FluxVLA Cosmos3.

    Caller owns per-episode previous actions and must serialize model access.
    Each request starts after execution_horizon actions of the previous chunk.
    Call set_previous(None) on episode reset. This keeps RNG and lane state out
    of the sampler and preserves the original sampler for the first request.
    Joint video/action generation retains the original video velocity and
    scheduler. The full action Jacobian treats current video latents as fixed;
    no additional guidance is applied to the video latent variables.
    ``sampler='euler'`` updates both modalities with flow Euler on the original
    UniPC time grid. With zero guidance it is a plain Euler control. The model's
    vendor config stays at UniPC solely to build that identical time grid;
    callers must record ``sampler`` as the actual solver in experiment audits.
    """

    def __init__(self, model, config=RTCConfig(), *, sampler="unipc"):
        if sampler not in {"unipc", "euler"}:
            raise ValueError("RTC sampler must be unipc or euler")
        self.model = model
        self.config = config
        self.sampler = sampler
        self.original_run = model._run_unipc_flow
        self.previous = None
        self.last_audit = {}
        # Input derivatives remain enabled, without allocating parameter grads.
        model.requires_grad_(False)
        model._run_unipc_flow = self.run

    def set_previous(self, previous):
        self.previous = None if previous is None else previous.detach()

    def run(self, flow, vision_latents, action_tokens):
        cfg = self.config
        self.last_audit = {
            "guided_steps": 0,
            "has_previous": self.previous is not None,
            "use_vjp": cfg.use_vjp,
            "sampler": self.sampler,
        }
        guided = self.previous is not None and cfg.max_guidance_weight > 0 and cfg.overlap_horizon > 0
        if not guided and self.sampler == "unipc":
            return self.original_run(flow, vision_latents, action_tokens)
        targets = self.model._target_order(flow)
        if "action" not in targets:
            raise ValueError("RTC requires generated actions")
        if flow.sequence_plan.condition_frame_indexes_action:
            raise ValueError("RTC adapter expects no hard-conditioned action prefix")
        horizon = action_tokens.shape[1]
        if guided:
            if self.previous.shape != action_tokens.shape:
                raise ValueError("Previous action chunk shape changed")
            if cfg.execution_horizon + cfg.overlap_horizon > horizon:
                raise ValueError("Overlap exceeds remaining actions in previous chunk")
            target = torch.zeros_like(action_tokens)
            target[:, : cfg.overlap_horizon] = self.previous[
                :, cfg.execution_horizon : cfg.execution_horizon + cfg.overlap_horizon
            ]
            weights = prefix_weights(
                cfg.inference_delay, cfg.overlap_horizon, horizon, cfg.schedule, device=action_tokens.device
            )
        schedulers = {
            target: self.model._build_unipc_scheduler(flow.sampling_config, flow.device) for target in targets
        }
        if self.sampler == "euler":
            schedulers = {name: FlowEulerScheduler(schedule) for name, schedule in schedulers.items()}
        scheduler = schedulers["action"]
        if self.sampler == "euler":
            self.last_audit.update(
                sigmas=scheduler.sigmas.cpu().tolist(),
                model_timesteps=scheduler.timesteps.cpu().tolist(),
                time_grid_source="original_unipc_scheduler",
            )
        self.last_audit.update(
            previous_start=cfg.execution_horizon,
            overlap=cfg.overlap_horizon if guided else 0,
            mask=weights.cpu().tolist() if guided else [],
            raw_action_dim=flow.raw_action_dim_value,
            sigma_source="scheduler.sigmas (not rounded integer timestep)",
            sampled_targets=targets,
            vjp_variables="normalized action tokens; current vision latents fixed",
        )
        for index, timestep in enumerate(scheduler.timesteps):
            other_velocities = {}

            def velocity_fn(x):
                velocities = self.model._guided_flow_velocity(flow, vision_latents, x, timestep)
                other_velocities.update({key: value.detach() for key, value in velocities.items() if key != "action"})
                velocity = velocities["action"]
                if cfg.use_vjp and not velocity.requires_grad:
                    raise RuntimeError("The velocity model detached actions; full RTC VJP is unavailable")
                return velocity

            if guided:
                velocity = corrected_velocity(
                    action_tokens,
                    velocity_fn,
                    target,
                    weights,
                    scheduler.sigmas[index],
                    cfg.max_guidance_weight,
                    raw_dim=flow.raw_action_dim_value,
                    use_vjp=cfg.use_vjp,
                )
            else:
                velocities = self.model._guided_flow_velocity(flow, vision_latents, action_tokens, timestep)
                velocity = velocities["action"]
                other_velocities.update({key: value for key, value in velocities.items() if key != "action"})
            if "vision" in targets:
                vision_latents = schedulers["vision"].step(
                    model_output=other_velocities["vision"],
                    timestep=timestep,
                    sample=vision_latents,
                    return_dict=False,
                )[0]
                vision_latents = self.model._restore_conditioned_vision(flow, vision_latents)
            action_tokens = scheduler.step(
                model_output=velocity,
                timestep=timestep,
                sample=action_tokens,
                return_dict=False,
            )[0]
            action_tokens = self.model._restore_conditioned_actions(flow, action_tokens)
            self.last_audit["guided_steps"] += int(guided)
        if guided:
            self.last_audit["normalized_overlap_rmse"] = float(
                (
                    action_tokens[:, : cfg.overlap_horizon, : flow.raw_action_dim_value].float()
                    - target[:, : cfg.overlap_horizon, : flow.raw_action_dim_value].float()
                )
                .square()
                .mean()
                .sqrt()
            )
        return vision_latents, action_tokens
