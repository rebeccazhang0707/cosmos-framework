# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""RTC time convention, Jacobian and overlap alignment regression tests."""

import unittest
from types import SimpleNamespace

import torch

from cosmos_framework.inference.rtc_guidance import (
    Cosmos3RTC,
    FlowEulerScheduler,
    RTCConfig,
    corrected_velocity,
    prefix_weights,
)


class RTCGuidanceTest(unittest.TestCase):
    def test_euler_matches_diffusers_on_exact_nonuniform_grid(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        sigmas = torch.tensor([0.999, 0.94, 0.71, 0.25, 0.0])
        timesteps = torch.tensor([999, 940, 710, 250])
        schedule = SimpleNamespace(sigmas=sigmas, timesteps=timesteps)
        for dtype in (torch.float32, torch.bfloat16):
            actual = FlowEulerScheduler(schedule)
            reference = FlowMatchEulerDiscreteScheduler()
            reference.sigmas = sigmas.clone()
            reference.timesteps = timesteps.float()
            reference._step_index = 0
            x = torch.tensor([[[0.2, -0.7], [0.5, 0.3]]], dtype=dtype)
            expected = x.clone()
            for timestep in timesteps:
                velocity = (0.3 * x.float().sin() + 0.2).to(dtype)
                reference_velocity = (0.3 * expected.float().sin() + 0.2).to(dtype)
                x = actual.step(model_output=velocity, timestep=timestep, sample=x)[0]
                # Compare FP32 accumulation, then restore the model's dtype.
                expected = reference.step(reference_velocity.float(), timestep.float(), expected.float()).prev_sample
                expected = expected.to(dtype)
                torch.testing.assert_close(x, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual.sigmas, sigmas, rtol=0, atol=0)
            torch.testing.assert_close(actual.timesteps, timesteps, rtol=0, atol=0)
            self.assertEqual(actual.step_index, 4)

    def test_euler_rejects_missing_endpoint_and_out_of_order_steps(self):
        with self.assertRaises(ValueError):
            FlowEulerScheduler(SimpleNamespace(sigmas=torch.tensor([0.9]), timesteps=torch.tensor([900])))
        scheduler = FlowEulerScheduler(
            SimpleNamespace(sigmas=torch.tensor([0.9, 0.4, 0.0]), timesteps=torch.tensor([900, 400]))
        )
        with self.assertRaises(ValueError):
            scheduler.step(model_output=torch.ones(1), timestep=400, sample=torch.zeros(1))

    def test_euler_joint_sampling_zero_guidance_and_history(self):
        class JointModel(torch.nn.Module):
            def _run_unipc_flow(self, *args):
                raise AssertionError("Euler must not run the UniPC update")

            def _target_order(self, flow):
                return ["vision", "action"]

            def _build_unipc_scheduler(self, *args):
                return SimpleNamespace(sigmas=torch.tensor([0.8, 0.4, 0.0]), timesteps=torch.tensor([800, 400]))

            def _guided_flow_velocity(self, flow, vision, actions, timestep):
                return {"vision": vision * 0.1 + actions.mean(), "action": actions * 0.2 + vision.mean() * 0.1}

            def _restore_conditioned_vision(self, flow, vision):
                vision[:, 0] = 2
                return vision

            def _restore_conditioned_actions(self, flow, actions):
                actions[..., 1:] = 0
                return actions

        flow = SimpleNamespace(
            sequence_plan=SimpleNamespace(condition_frame_indexes_action=[]),
            raw_action_dim_value=1,
            sampling_config={},
            device="cpu",
        )
        config = RTCConfig(execution_horizon=2, overlap_horizon=2)
        adapter = Cosmos3RTC(JointModel(), config, sampler="euler")
        vision = torch.tensor([[[2.0], [1.0]]])
        actions = torch.zeros(1, 4, 2)
        with torch.no_grad():
            first = adapter.run(flow, vision.clone(), actions.clone())
            self.assertEqual(adapter.last_audit["guided_steps"], 0)
            adapter.set_previous(torch.ones_like(actions))
            adapter.config = RTCConfig(execution_horizon=2, overlap_horizon=2, max_guidance_weight=0)
            disabled = adapter.run(flow, vision.clone(), actions.clone())
            for a, b in zip(first, disabled):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            adapter.config = config
            guided = adapter.run(flow, vision.clone(), actions.clone())
        self.assertEqual(adapter.last_audit["guided_steps"], 2)
        self.assertEqual(adapter.last_audit["sampler"], "euler")
        self.assertTrue(torch.isfinite(guided[1]).all())
        self.assertGreater(float(guided[1][:, :2, 0].mean()), float(first[1][:, :2, 0].mean()))
        torch.testing.assert_close(guided[0][:, 0], vision[:, 0])
        torch.testing.assert_close(guided[1][..., 1], torch.zeros_like(guided[1][..., 1]))

    def test_reference_mask(self):
        actual = prefix_weights(2, 6, 10, "linear")
        torch.testing.assert_close(actual, torch.tensor([1, 1, 0.8, 0.6, 0.4, 0.2, 0, 0, 0, 0]))
        zero_delay = prefix_weights(0, 16, 32)
        self.assertTrue(torch.all(zero_delay[:16] > 0))
        self.assertEqual(torch.count_nonzero(zero_delay[16:]), 0)
        self.assertTrue(torch.all(zero_delay[:-1] >= zero_delay[1:]))

    def test_vjp_couples_future_actions_and_has_correct_noise_time_sign(self):
        # v=A*x, clean=(I-sigma*A)*x. The analytic correction is J^T*error.
        matrix = torch.tensor([[0.1, 0.7], [-0.2, 0.4]])
        x = torch.tensor([[[0.2], [-0.3]]])
        target = torch.tensor([[[0.8], [9.0]]])
        weights = torch.tensor([1.0, 0.0])
        sigma = 0.3

        def fn(z):
            return (matrix @ z[0]).unsqueeze(0)

        jacobian = torch.eye(2) - sigma * matrix
        error = (target[0] - jacobian @ x[0]) * weights[:, None]
        gain = ((1 - sigma) ** 2 + sigma**2) / (sigma * (1 - sigma))
        expected = fn(x) - gain * (jacobian.T @ error).unsqueeze(0)
        with torch.no_grad():
            actual = corrected_velocity(x, fn, target, weights, sigma, 5, raw_dim=1)
        torch.testing.assert_close(actual, expected)
        approximate = corrected_velocity(x, fn, target, weights, sigma, 5, raw_dim=1, use_vjp=False)
        self.assertFalse(torch.allclose(actual, approximate))

    def test_constant_velocity_guides_toward_target(self):
        x = torch.zeros(1, 3, 2)
        result = corrected_velocity(x, torch.zeros_like, torch.ones_like(x), torch.ones(3), 0.5, 5, raw_dim=1)
        # Integrating toward smaller sigma must move toward positive target.
        self.assertTrue(torch.all((x - 0.1 * result)[..., 0] > 0))
        torch.testing.assert_close(result[..., 1], torch.zeros(1, 3))

    def test_disabled_is_exact_and_does_not_enable_grad(self):
        x = torch.randn(1, 4, 2)

        def fn(z):
            return z.square()

        result = corrected_velocity(x, fn, torch.ones_like(x), torch.ones(4), 0.3, 0, raw_dim=2)
        self.assertTrue(torch.equal(result, fn(x)))

    def test_adapter_shifts_previous_tail_and_first_request_uses_original(self):
        class Scheduler:
            sigmas = [0.5]
            timesteps = [500]

            def step(self, *, model_output, **unused):
                return (-model_output,)

        class Model(torch.nn.Module):
            def _run_unipc_flow(self, flow, vision, actions):
                return vision, actions

            def _target_order(self, flow):
                return ["action"]

            def _build_unipc_scheduler(self, *unused):
                return Scheduler()

            def _guided_flow_velocity(self, flow, vision, x, timestep):
                return {"action": x * 0}

            def _restore_conditioned_actions(self, flow, actions):
                return actions

        model = Model()
        rtc = Cosmos3RTC(model, RTCConfig(execution_horizon=2, overlap_horizon=2))
        flow = SimpleNamespace(
            sequence_plan=SimpleNamespace(condition_frame_indexes_action=[]),
            raw_action_dim_value=1,
            sampling_config={},
            device="cpu",
        )
        x = torch.zeros(1, 4, 1)
        self.assertIs(model._run_unipc_flow(flow, None, x)[1], x)
        previous = torch.tensor([[[99.0], [98.0], [2.0], [3.0]]])
        rtc.set_previous(previous)
        result = model._run_unipc_flow(flow, None, x)[1]
        expected = torch.tensor([[[2.0], [3.0], [0.0], [0.0]]]) * prefix_weights(0, 2, 4)[None, :, None] * 2
        torch.testing.assert_close(result, expected)
        rtc.set_previous(None)
        self.assertIs(model._run_unipc_flow(flow, None, x)[1], x)

        class JointModel(Model):
            calls = 0

            def _target_order(self, flow):
                return ["vision", "action"]

            def _guided_flow_velocity(self, flow, vision, x, timestep):
                self.calls += 1
                return {"action": x * 0, "vision": vision * 3 + x.sum()}

            def _restore_conditioned_vision(self, flow, vision):
                return vision

        joint_model = JointModel()
        joint_rtc = Cosmos3RTC(joint_model, RTCConfig(execution_horizon=2, overlap_horizon=2))
        joint_rtc.set_previous(previous)
        video, actions = joint_model._run_unipc_flow(flow, torch.ones(1, 2, 1), x)
        torch.testing.assert_close(actions, expected)
        torch.testing.assert_close(video, torch.full((1, 2, 1), -3.0))
        self.assertEqual(joint_model.calls, 1)

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            RTCConfig(inference_delay=17)
        with self.assertRaises(ValueError):
            RTCConfig(max_guidance_weight=float("nan"))
        with self.assertRaises(ValueError):
            prefix_weights(3, 2, 4)


if __name__ == "__main__":
    unittest.main()
