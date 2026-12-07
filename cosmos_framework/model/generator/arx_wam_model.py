# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Held-out flow-matching validation for the ARX WAM recipe."""

import zlib

import torch

from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel


class ARXWAMModel(OmniMoTModel):
    def _get_training_inputs(self, data_batch, iteration):
        if self.training:
            return super()._get_training_inputs(data_batch, iteration)
        # Keep held-out observations out of training sample counters and the CP cache.
        return self._prepare_training_data(data_batch, iteration)

    @torch.no_grad()
    def validation_step(self, data_batch, iteration):
        if self.training or (self.parallel_dims is not None and self.parallel_dims.cp_enabled):
            raise RuntimeError("ARX validation requires eval mode and context parallel degree 1")

        # The loader emits one clip per rank. Key the noise to the episode so that
        # each checkpoint is scored with the same flow-matching targets.
        seed = zlib.crc32(data_batch["__key__"][0].encode())
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.random.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            output, loss = self.training_step(data_batch, iteration=seed)

        return {
            "flow_matching_loss_action": output["flow_matching_loss_action"],
            "flow_matching_loss_vision": output["flow_matching_loss_vision"],
        }, loss
