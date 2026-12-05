"""Feedback-only motion checks, independent of policy setpoint derivatives."""

from dataclasses import dataclass

import numpy as np

ARM_INDICES = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
JOINT_NAMES = tuple(
    [f"left_joint{i}" for i in range(1, 7)]
    + ["left_gripper"]
    + [f"right_joint{i}" for i in range(1, 7)]
    + ["right_gripper"]
)


@dataclass(frozen=True)
class MotionFault:
    code: str
    joint: str
    value: float
    threshold: float
    units: str

    def __str__(self):
        return f"{self.code}: {self.joint}={self.value:.6g} {self.units}, threshold={self.threshold:.6g}"


class MeasuredMotionMonitor:
    """Latch measured overspeed, gross separation, or stale/invalid feedback.

    Acceleration is a diagnostic estimate from SDK-reported velocity, never a
    finite difference of positions. No acceleration/jerk trip is implemented.
    Each arm uses the SDK's completed-feedback-cycle timestamp, not camera or
    policy publication time. Thresholds are experiment settings, not validated
    physical safety guarantees. Faults require explicit process restart.
    """

    def __init__(
        self,
        arm_velocity=6.0,
        gripper_velocity=None,
        arm_separation=1.0,
        velocity_dwell_s=0.02,
        separation_dwell_s=0.05,
        stale_s=0.1,
    ):
        for name, value in locals().copy().items():
            if name == "self" or (name == "gripper_velocity" and value is None):
                continue
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.velocity_limit = np.full(14, arm_velocity, dtype=float)
        self.velocity_limit[[6, 13]] = np.inf if gripper_velocity is None else gripper_velocity
        self.separation_limit = arm_separation
        self.velocity_dwell_s, self.separation_dwell_s, self.stale_s = velocity_dwell_s, separation_dwell_s, stale_s
        self.velocity_since = np.full(14, np.nan)
        self.separation_since = np.full(14, np.nan)
        self.acceleration = np.zeros(14)
        self.previous = None
        self.fault = None

    def _trip(self, code, index, value, threshold, units):
        self.fault = MotionFault(code, JOINT_NAMES[index], float(value), float(threshold), units)
        return self.fault

    def evaluate(self, q, velocity, effort, feedback_time, command, *, now, wall_time):
        if self.fault is not None:
            return self.fault
        q, velocity, effort, feedback_time = [np.asarray(x, dtype=float) for x in (q, velocity, effort, feedback_time)]
        for name, value in [
            ("position", q),
            ("velocity", velocity),
            ("effort", effort),
            ("feedback_time", feedback_time),
        ]:
            if value.shape != (14,) or not np.isfinite(value).all():
                return self._trip("invalid_" + name, 0, np.nan, 0, "invalid")
        age = wall_time - feedback_time
        stale = np.flatnonzero((age > self.stale_s) | (age < -self.stale_s))
        if len(stale):
            i = int(stale[0])
            return self._trip("stale_feedback", i, age[i], self.stale_s, "s")
        if self.previous is not None:
            old_time, old_velocity = self.previous
            dt = feedback_time - old_time
            if np.any(dt < 0):
                return self._trip("feedback_clock_regressed", int(np.argmin(dt)), dt.min(), 0, "s")
            fresh = dt > 0
            self.acceleration[fresh] = (
                0.2 * (velocity[fresh] - old_velocity[fresh]) / dt[fresh] + 0.8 * self.acceleration[fresh]
            )
        self.previous = feedback_time.copy(), velocity.copy()
        excess = np.abs(velocity) > self.velocity_limit
        self.velocity_since[~excess] = np.nan
        self.velocity_since[excess & np.isnan(self.velocity_since)] = now
        tripped = np.flatnonzero(excess & (now - self.velocity_since >= self.velocity_dwell_s))
        if len(tripped):
            i = int(tripped[0])
            return self._trip(
                "measured_overspeed",
                i,
                abs(velocity[i]),
                self.velocity_limit[i],
                "normalized/s" if i in (6, 13) else "rad/s",
            )
        if command is not None:
            command = np.asarray(command)
            if command.shape != (14,) or not np.isfinite(command).all():
                return self._trip("invalid_command", 0, np.nan, 0, "invalid")
            gap = np.abs(command - q)
            excess = np.zeros(14, dtype=bool)
            excess[ARM_INDICES] = gap[ARM_INDICES] > self.separation_limit
            self.separation_since[~excess] = np.nan
            self.separation_since[excess & np.isnan(self.separation_since)] = now
            tripped = np.flatnonzero(excess & (now - self.separation_since >= self.separation_dwell_s))
            if len(tripped):
                i = int(tripped[0])
                return self._trip("leader_follower_separation", i, gap[i], self.separation_limit, "rad")
        else:
            self.separation_since[:] = np.nan
        return None
