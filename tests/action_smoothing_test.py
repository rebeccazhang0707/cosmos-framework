import unittest

import numpy as np

from cosmos_framework.inference.action_smoothing import EMAActionFilter


class EMAActionFilterTest(unittest.TestCase):
    def test_step_response_and_gripper_passthrough(self):
        actions = np.array([[0, 0], [1, 1], [1, 0], [1, 1]], dtype=np.float32)
        result = EMAActionFilter(0.5, (0,)).apply(actions)
        np.testing.assert_array_equal(result[:, 0], [0, 0.5, 0.75, 0.875])
        np.testing.assert_array_equal(result[:, 1], actions[:, 1])
        np.testing.assert_array_equal(actions[:, 0], [0, 1, 1, 1])

    def test_chunk_boundaries_reset_and_session_isolation(self):
        actions = np.random.default_rng(0).normal(size=(64, 14)).astype(np.float32)
        joints = tuple(i for i in range(14) if i not in (6, 13))
        full = EMAActionFilter(0.5, joints).apply(actions)
        lane0, lane8 = EMAActionFilter(0.5, joints), EMAActionFilter(0.5, joints)
        prefix = lane0.apply(actions[:32])
        lane8.apply(-actions)
        suffix = lane0.apply(actions[32:])
        np.testing.assert_array_equal(np.concatenate([prefix, suffix]), full)
        lane0.reset()
        np.testing.assert_array_equal(lane0.apply(actions), full)
        np.testing.assert_array_equal(full[:, [6, 13]], actions[:, [6, 13]])

    def test_identity_and_invalid_input_do_not_corrupt_state(self):
        actions = np.random.default_rng(1).normal(size=(4, 14)).astype(np.float32)
        identity = EMAActionFilter(1, (0, 1))
        np.testing.assert_array_equal(identity.apply(actions), actions)
        for alpha in (0, -1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                EMAActionFilter(alpha, (0,))
        filt = EMAActionFilter(0.5, (0,))
        first = filt.apply(actions[:1])
        bad = actions.copy()
        bad[-1, 0] = float("nan")
        with self.assertRaises(ValueError):
            filt.apply(bad)
        following = filt.apply(actions[1:2])
        np.testing.assert_array_equal(following[:, 0], 0.5 * actions[1:2, 0] + 0.5 * first[:, 0])


if __name__ == "__main__":
    unittest.main()
