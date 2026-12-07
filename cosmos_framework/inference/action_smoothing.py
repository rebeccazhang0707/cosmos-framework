"""Stateful causal smoothing of denormalized joint position commands."""

import math

import numpy as np


class EMAActionFilter:
    """Apply ``y[t] = alpha*x[t] + (1-alpha)*y[t-1]`` to selected joints.

    Initialize from the first predicted action after reset. State carries across
    chunks; use a separate instance per episode/session. Unselected dimensions
    (for example grippers) pass through exactly. Call only for actions that will
    execute, since processing a chunk advances the state to its final action.
    """

    def __init__(self, alpha: float, joint_indices: tuple[int, ...]):
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("EMA alpha must be finite and in (0, 1]")
        if not joint_indices or len(set(joint_indices)) != len(joint_indices) or min(joint_indices) < 0:
            raise ValueError("Joint indices must be distinct nonnegative integers")
        self.alpha = float(alpha)
        self.joint_indices = tuple(joint_indices)
        self._previous = None
        self._action_dim = None

    def reset(self):
        self._previous = None
        self._action_dim = None

    def apply(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions)
        if actions.ndim != 2 or not np.issubdtype(actions.dtype, np.floating):
            raise ValueError("Actions must be a floating point [time, dimension] array")
        if max(self.joint_indices) >= actions.shape[1] or not np.isfinite(actions).all():
            raise ValueError("Actions must be finite and contain every selected joint")
        if self._action_dim is not None and self._action_dim != actions.shape[1]:
            raise ValueError("Action dimension changed within a session")
        output = actions.copy()
        indices = list(self.joint_indices)
        for row in output:
            current = row[indices]
            if self._previous is not None and self.alpha != 1:
                current = self.alpha * current + (1 - self.alpha) * self._previous
                row[indices] = current
            self._previous = current.copy()
            self._action_dim = actions.shape[1]
        return output
