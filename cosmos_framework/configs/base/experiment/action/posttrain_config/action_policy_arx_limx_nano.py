# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Warm-start the LimX Nano WAM on local ARX LeRobot v3 demonstrations."""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_policy_libero_nano import (
    action_policy_libero_nano,
)
from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.data.generator.action.datasets.arx_lerobot_dataset import (
    get_arx_limx_sft_dataset,
    get_arx_validation_dataloader,
)
from cosmos_framework.utils.lazy_config import LazyCall as L

action_policy_arx_limx_nano = copy.deepcopy(action_policy_libero_nano)
cfg = action_policy_arx_limx_nano
cfg.job.name = "action_policy_arx_limx_nano"
cfg.model["_target_"] = "cosmos_framework.model.generator.arx_wam_model.ARXWAMModel"
cfg.model.config = copy.deepcopy(NANO_MODEL_CONFIG)
cfg.model.config.max_num_tokens_after_packing = -1
cfg.model.config.rectified_flow_training_config.loss_scale = 10.0
cfg.model.config.tokenizer.encode_exact_durations = [33]
# Unlike base-checkpoint adaptation, retain the pretrained action heads.
cfg.checkpoint.keys_to_skip_loading = ["net_ema."]
cfg.checkpoint.load_path = "${oc.env:LIMX_DCP_PATH}"

cfg.dataloader_train.dataset_name = "action_arx_limx"
cfg.dataloader_train.max_samples_per_batch = 8
cfg.dataloader_train.dataloader.batch_size = 8
cfg.dataloader_train.dataloader.prefetch_factor = 2
cfg.dataloader_train.dataloader.datasets = dict(
    arx=dict(
        ratio=1,
        dataset=L(get_arx_limx_sft_dataset)(
            root="${oc.env:ARX_ROOT}",
            tasks=["hang_mug", "insert_plug", "sweep_blocks", "put_cubes"],
            action_stats_path="${oc.env:LIMX_STATS_PATH}",
            tokenizer_config="${model.config.vlm_config.tokenizer}",
            max_action_dim="${model.config.max_action_dim}",
            split="train",
            val_fraction=0.05,
            split_seed=42,
        ),
    ),
)
cfg.dataloader_val = L(get_arx_validation_dataloader)(
    dataset="${dataloader_train.dataloader.datasets.arx.dataset}",
    enabled="${trainer.run_validation}",
    num_workers=0,
    _recursive_=False,
)

ConfigStore.instance().store(group="experiment", package="_global_", name="action_policy_arx_limx_nano", node=cfg)
