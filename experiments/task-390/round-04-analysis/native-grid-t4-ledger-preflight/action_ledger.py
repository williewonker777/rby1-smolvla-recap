"""Prospective CPU-testable action boundary ledger; contains no launch authority.

Call selected(t, action, target, flags) with ACTUAL collector locals after action
selection, then apply(t, target, flags, original_apply) at the actuator boundary.
Only completed callbacks are committed. Any misuse/failure permanently poisons
this instance. Expected arrays are used solely by verify_prefix, never capture.
"""
import numpy as np


class ExactActionLedger:
    def __init__(self):
        self._rows = []
        self._pending = None
        self.failed = False

    def _require(self, condition, reason):
        if self.failed or not condition:
            self.failed = True
            raise ValueError(reason)

    def _vector(self, value, size):
        try:
            a = np.asarray(value)
        except Exception:
            self.failed = True
            raise
        self._require(a.shape == (size,) and a.dtype.kind == 'f' and np.isfinite(a).all(),
                      'invalid finite floating vector')
        return a.copy()

    def _flags(self, flags):
        self._require(isinstance(flags, (tuple, list)) and len(flags) == 2
                      and all(type(v) is bool for v in flags), 'flags must be right,left bools')
        return tuple(flags)

    def selected(self, t, raw_action16, selected_target18, flags):
        """Capture actual action-selection locals, before any apply call."""
        self._require(type(t) is int and t == len(self._rows) and self._pending is None,
                      'duplicate, skipped or pending selection')
        action = self._vector(raw_action16, 16)
        target = self._vector(selected_target18, 18)
        flags = self._flags(flags)
        self._require(flags == tuple(bool(v > .5) for v in action[14:]),
                      'selected grip flags differ from threshold decisions')
        self._pending = (action, target, flags)

    def apply(self, t, actual_target18, flags, original_apply):
        """Call unchanged guarded actuator callback once; do not reset or retry."""
        self._require(type(t) is int and t == len(self._rows) and self._pending is not None,
                      'apply without unique selection')
        actual = self._vector(actual_target18, 18)
        flags = self._flags(flags)
        action, selected_target, selected_flags = self._pending
        self._require(np.array_equal(actual, selected_target) and flags == selected_flags,
                      'target or grip flags changed after selection')
        try:
            result = original_apply(actual_target18)
            self._require(np.array_equal(np.asarray(actual_target18), actual),
                          'actuator callback mutated target argument')
        except BaseException:
            self.failed = True
            raise
        self._rows.append((action, flags, actual))
        self._pending = None
        return result

    def arrays(self):
        """Copies; not physical completion evidence and not authorization."""
        return (np.asarray([r[0] for r in self._rows]).reshape(-1, 16).copy(),
                np.asarray([r[1] for r in self._rows], dtype=bool).reshape(-1, 2).copy(),
                np.asarray([r[2] for r in self._rows]).reshape(-1, 18).copy())

    def verify_prefix(self, expected_actions, expected_targets, count):
        self._require(type(count) is int and count > 0 and len(self._rows) == count
                      and self._pending is None, 'incomplete or pending exact prefix')
        actions, flags, targets = self.arrays()
        self._require(np.array_equal(actions, expected_actions)
                      and np.array_equal(targets, expected_targets)
                      and np.array_equal(flags, np.asarray(expected_actions)[:, 14:] > .5),
                      'different original raw actions, flags or applied targets')
        return actions, flags, targets
