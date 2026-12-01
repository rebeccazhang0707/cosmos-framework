# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Continue the LimX RoboDojo Nano policy on the four ARX tasks."""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.callbacks.arx_validation import ARXValidationMetrics
from cosmos_framework.configs.base.experiment.action.posttrain_config.action_policy_droid_nano import (
    action_policy_droid_nano,
)
from cosmos_framework.data.generator.action.datasets.arx_lerobot_dataset import (
    get_arx_limx_sft_dataset,
    get_arx_validation_dataloader,
)
from cosmos_framework.utils.lazy_config import LazyCall as L

action_policy_arx_limx_nano = copy.deepcopy(action_policy_droid_nano)
cfg = action_policy_arx_limx_nano

# Keep domain 31 local to this single-embodiment experiment: existing framework
# recipes retain their own domain mapping.
cfg.dataloader_train.dataset_name = "action_arx_limx"
cfg.dataloader_train.dataloader.num_workers = 4
cfg.dataloader_train.dataloader.batch_size = 8
train_dataset = L(get_arx_limx_sft_dataset)(
    root="${oc.env:ARX_ROOT}",
    tasks=["hang_mug", "insert_plug", "sweep_blocks", "put_cubes"],
    action_stats_path="${oc.env:LIMX_STATS_PATH}",
    tokenizer_config="${model.config.vlm_config.tokenizer}",
    domain_id=31,
    fps=25,
    chunk_length=32,
    max_action_dim="${model.config.max_action_dim}",
    split="train",
    val_fraction=0.05,
    split_seed=42,
)
cfg.dataloader_train.dataloader.datasets = dict(arx=dict(ratio=1, dataset=train_dataset))
cfg.dataloader_val = L(get_arx_validation_dataloader)(
    dataset="${dataloader_train.dataloader.datasets.arx.dataset}",
    enabled="${trainer.run_validation}",
    num_workers=0,
    _recursive_=False,
)
cfg.model._target_ = "cosmos_framework.model.generator.arx_wam_model.ARXWAMModel"
cfg.trainer.callbacks.arx_validation = L(ARXValidationMetrics)(
    action_stats_path="${dataloader_train.dataloader.datasets.arx.dataset.action_stats_path}",
    action_plot_steps=30,
    action_plot_shift=10.0,
)

# LimX uses joint video/action generation with no prepended state. Retain
# the generation/adapter parameter selection and native WAM loss implementation.
cfg.model.config.rectified_flow_training_config.loss_scale = 10.0
cfg.model.config.rectified_flow_training_config.action_loss_weight = 10.0
cfg.model.config.ema.enabled = False
cfg.checkpoint.keys_to_skip_loading = ["net_ema."]
cfg.checkpoint.strict_resume = False

ConfigStore.instance().store(group="experiment", package="_global_", name="action_policy_arx_limx_nano", node=cfg)
