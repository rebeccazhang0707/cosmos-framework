# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Episode leakage and native recipe composition regressions."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from cosmos_framework.data.generator.action.datasets.arx_episode_split import split_arx_episodes


class ARXSplitTest(unittest.TestCase):
    def test_disjoint_stratified_and_order_independent(self):
        episodes = [{"episode_index": i, "tasks": [f"instruction_{i // 50}"]} for i in range(100)]
        train, val = split_arx_episodes(episodes, task="charger", val_fraction=0.1, seed=42)
        train_ids = {e["episode_index"] for e in train}
        val_ids = {e["episode_index"] for e in val}
        self.assertEqual(len(val), 10)
        # Preserve membership from the target branch's original ARX splitter.
        self.assertEqual(val_ids, {25, 39, 43, 46, 48, 57, 67, 77, 87, 90})
        self.assertFalse(train_ids & val_ids)
        self.assertEqual(train_ids | val_ids, set(range(100)))
        self.assertEqual(sum(e["tasks"] == ["instruction_0"] for e in val), 5)
        _, reordered = split_arx_episodes(episodes[::-1], task="charger", val_fraction=0.1, seed=42)
        self.assertEqual(val_ids, {e["episode_index"] for e in reordered})
        _, other_seed = split_arx_episodes(episodes, task="charger", val_fraction=0.1, seed=43)
        self.assertNotEqual(val_ids, {e["episode_index"] for e in other_seed})

    def test_small_groups_retain_training_data(self):
        episodes = [
            {"episode_index": 0, "tasks": ["singleton"]},
            {"episode_index": 1, "tasks": ["pair"]},
            {"episode_index": 2, "tasks": ["pair"]},
        ]
        train, val = split_arx_episodes(episodes, task="charger", val_fraction=0.99, seed=42)
        self.assertIn(episodes[0], train)
        self.assertEqual(len(train), 2)
        self.assertEqual(len(val), 1)

    def test_invalid_fraction_and_duplicate_identity(self):
        for fraction in (0, 1, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                split_arx_episodes([], task="charger", val_fraction=fraction, seed=42)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            split_arx_episodes([{"episode_index": 0}] * 2, task="charger", val_fraction=0.1, seed=42)


class ARXRecipeTest(unittest.TestCase):
    def test_native_toml_composes_with_disjoint_validation_and_pretrained_actions(self):
        from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml

        root = Path(__file__).resolve().parents[1]
        with patch.dict(
            os.environ,
            ARX_ROOT="/tmp/arx-config-test/data",
            LIMX_STATS_PATH="/tmp/arx-config-test/stats.json",
            LIMX_DCP_PATH="/tmp/arx-config-test/checkpoint",
            WAN_VAE_PATH="/tmp/arx-config-test/vae.pth",
        ):
            cfg = load_experiment_from_toml(root / "examples/toml/sft_config/action_policy_arx_limx_nano.toml")
            dataset = cfg.dataloader_train.dataloader.datasets.arx.dataset
            self.assertEqual(dataset.split, "train")
            self.assertEqual(dataset.chunk_length, 32)
            self.assertEqual(dataset.domain_id, 31)
            self.assertEqual(dataset.fps, 25)
            self.assertTrue(cfg.dataloader_val.enabled)
            self.assertFalse(cfg.dataloader_val._recursive_)
            self.assertEqual(cfg.dataloader_val.dataset.root, dataset.root)
            self.assertEqual(cfg.model.config.tokenizer.encode_exact_durations, [33])
            self.assertTrue(cfg.model.config.diffusion_expert_config.load_weights_from_pretrained)
            self.assertFalse(cfg.model.config.ema.enabled)
            self.assertEqual(cfg.trainer.callbacks.arx_validation.action_plot_steps, 30)
            self.assertEqual(cfg.trainer.callbacks.arx_validation.action_plot_shift, 10.0)
            self.assertEqual(cfg.model.config.rectified_flow_training_config.image_loss_scale, 1.0)
            self.assertEqual(cfg.checkpoint.keys_to_skip_loading, ["net_ema."])
            self.assertEqual(cfg.trainer.grad_accum_iter, 64)
            self.assertIn("ARXWAMModel", str(cfg.model._target_))


if __name__ == "__main__":
    unittest.main()
