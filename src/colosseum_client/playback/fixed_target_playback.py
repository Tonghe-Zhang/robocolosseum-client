"""Bounded interpolation of immutable absolute joint targets."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


class FixedTargetPlayback:
    """Quintic joint interpolation, with wall-time velocity/acceleration bounds.

    Every row has one fixed endpoint. Slowing playback changes only its timing;
    it never integrates an EEF delta again. Arms use radians and grippers use
    normalized travel, with their own velocity bound.
    """

    def __init__(self, start, target, control_dt, speed, start_time):
        self.start = np.asarray(start, dtype=np.float64).copy()
        self.target = np.asarray(target, dtype=np.float64).copy()
        if self.start.shape != (14,) or self.target.shape != (14,):
            raise ValueError("Playback needs two 14-dimensional absolute joint targets")
        if not np.isfinite(self.start).all() or not np.isfinite(self.target).all():
            raise ValueError("Playback targets must be finite")
        if not np.isfinite(speed) or not 0.25 <= speed <= 1.0:
            raise ValueError("Playback speed must be between 0.25 and 1.0")
        if not np.isfinite(control_dt) or control_dt <= 0 or not np.isfinite(start_time):
            raise ValueError("Playback needs positive control_dt and finite start_time")
        self.speed = float(speed)
        self.start_time = float(start_time)
        distance = np.abs(self.target - self.start)
        arm_distance = float(np.max(distance[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]))
        grip_distance = float(np.max(distance[[6, 13]]))
        # max ds/du = 15/8; max |d²s/du²| = 10/sqrt(3).
        self.duration = max(
            control_dt / self.speed,
            1.875 * arm_distance / (6.0 * self.speed),
            math.sqrt((10.0 / math.sqrt(3.0)) * arm_distance / (60.0 * self.speed**2)),
            1.875 * grip_distance / (2.0 * self.speed),
        )

    def sample(self, now):
        """Return ``(absolute_target, finished)`` at a monotonic wall-clock time."""
        if not np.isfinite(now):
            raise ValueError("Playback sample time must be finite")
        progress = (now - self.start_time) / self.duration
        if progress >= 1.0:
            return self.target.copy(), True
        if progress <= 0.0:
            return self.start.copy(), False
        blend = progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))
        return self.start + blend * (self.target - self.start), False


class StationaryTargetPlayback:
    """Quintic settling from the current velocity back to the current position.

    Per-joint durations shorten near a position limit. The maximum excursion is
    ``16/81 * abs(velocity) * duration`` and speed never exceeds its initial
    magnitude. An outward command already at a limit stops at that limit.
    """

    def __init__(self, start, velocity, duration, start_time, bounds):
        self.start = np.array(start, dtype=np.float64, copy=True)
        self.velocity = np.array(velocity, dtype=np.float64, copy=True)
        self.bounds = np.array(bounds, dtype=np.float64, copy=True)
        if self.start.ndim != 1 or self.start.size == 0 or self.velocity.shape != self.start.shape:
            raise ValueError("Stationary playback needs equally sized nonempty position and velocity vectors")
        if not np.isfinite(self.start).all() or not np.isfinite(self.velocity).all():
            raise ValueError("Stationary playback state must be finite")
        if (
            self.bounds.shape != (self.start.size, 2)
            or np.isnan(self.bounds).any()
            or np.any(self.bounds[:, 0] > self.bounds[:, 1])
        ):
            raise ValueError("Stationary playback bounds must match the joint count, ordered and without NaNs")
        if np.any(self.start < self.bounds[:, 0]) or np.any(self.start > self.bounds[:, 1]):
            raise ValueError("Stationary playback must start within joint limits")
        if not np.isfinite(duration) or duration <= 0 or not np.isfinite(start_time):
            raise ValueError("Stationary playback needs a positive duration and finite start time")
        self.start_time = float(start_time)
        self.target = self.start.copy()
        self.joint_durations = np.full_like(self.start, duration)
        moving = self.velocity != 0
        room = np.where(self.velocity > 0, self.bounds[:, 1] - self.start, self.start - self.bounds[:, 0])
        self.joint_durations[moving] = np.minimum(duration, room[moving] / np.abs(self.velocity[moving]) * (81 / 16))
        self.velocity[self.joint_durations == 0] = 0
        self.duration = float(self.joint_durations.max())

    def state(self, now):
        """Return position, velocity, and acceleration at the supplied time."""
        if not np.isfinite(now):
            raise ValueError("Stationary playback time must be finite")
        if now >= self.start_time + self.duration:
            return self.target.copy(), np.zeros_like(self.start), np.zeros_like(self.start)
        # A zero-duration joint is already resting at its position bound.
        u = np.ones_like(self.start)
        np.divide(now - self.start_time, self.joint_durations, out=u, where=self.joint_durations > 0)
        u = np.clip(u, 0, 1)
        remaining = 1 - u
        q = self.start + self.velocity * self.joint_durations * u * remaining**3 * (1 + 3 * u)
        v = self.velocity * remaining**2 * (1 + 2 * u - 15 * u**2)
        a = np.zeros_like(self.start)
        np.divide(
            -12 * self.velocity * u * remaining * (3 - 5 * u),
            self.joint_durations,
            out=a,
            where=self.joint_durations > 0,
        )
        return np.clip(q, self.bounds[:, 0], self.bounds[:, 1]), v, a


class ContinuousTargetPlayback:
    """A certified quintic that can be retargeted without resetting velocity.

    Supply ``state(now)`` as the next segment's initial position, velocity and
    acceleration. Every segment still approaches one immutable absolute target;
    it ends at rest only if no new target replaces it. A horizon of at least two
    action periods leaves room for the next row to arrive before that stop.

    Position and both derivative bounds are certified by the convex hull of
    Bernstein control points, with subdivision to tighten conservative hulls,
    rather than by checking sampled trajectory points. Joints may use different
    durations when a shared horizon would violate a limit. ``previous_remaining``
    optionally preserves a shorter existing braking horizon for a joint that
    cannot safely stretch its stop to another full pair of action periods.
    ``retarget_failure_policy="finish_previous_stop"`` allows an unresolved
    joint to finish its previous certified stop while retaining the requested
    target for an explicit later continuation.
    With nonzero initial derivatives, feasibility is not monotone in duration.
    A finite search therefore fails explicitly if it cannot find a certificate.
    """

    MAX_DURATION = 10.0
    _CANDIDATE_COUNT = 512

    def __init__(
        self,
        start,
        target,
        control_dt,
        speed,
        start_time,
        velocity=None,
        acceleration=None,
        bounds=None,
        previous_remaining=None,
        previous=None,
        retarget_failure_policy="raise",
    ):
        # Reuse endpoint and timing validation, without its rest-to-rest duration.
        validated = FixedTargetPlayback(start, target, control_dt, speed, start_time)
        self.start, self.target = validated.start, validated.target
        self.requested_target = self.target.copy()
        self.speed, self.start_time = validated.speed, validated.start_time
        if retarget_failure_policy not in ("raise", "finish_previous_stop"):
            raise ValueError("retarget_failure_policy must be 'raise' or 'finish_previous_stop'")
        self.retarget_failure_policy = retarget_failure_policy
        self.deferred_joints = np.zeros(14, dtype=bool)
        self.velocity = self._vector(np.zeros(14) if velocity is None else velocity, "velocity")
        self.acceleration = self._vector(np.zeros(14) if acceleration is None else acceleration, "acceleration")
        if bounds is None:
            bounds = np.tile([-np.inf, np.inf], (14, 1))
        self.bounds = np.asarray(bounds, dtype=np.float64).copy()
        if self.bounds.shape != (14, 2) or np.isnan(self.bounds).any() or np.any(self.bounds[:, 0] > self.bounds[:, 1]):
            raise ValueError("Playback bounds must have shape (14, 2), ordered and without NaNs")

        self.velocity_limit = np.full(14, 6.0 * self.speed)
        self.velocity_limit[[6, 13]] = 2.0 * self.speed
        self.acceleration_limit = np.full(14, 60.0 * self.speed**2)
        minimum = 2.0 * control_dt / self.speed
        if minimum > self.MAX_DURATION:
            raise ValueError("No certified continuous playback within the 10-second horizon")

        durations = np.geomspace(minimum, self.MAX_DURATION, self._CANDIDATE_COUNT)
        allowed = np.ones((len(durations), 14), dtype=bool)
        if previous_remaining is not None:
            remaining = self._vector(previous_remaining, "previous remaining duration")
            if np.any(remaining < 0):
                raise ValueError("Playback previous remaining durations must be nonnegative")
            joints = np.flatnonzero((remaining > 1e-9) & (remaining < minimum))
            durations = np.concatenate([durations, remaining[joints]])
            # Only its own joint may reuse an existing shorter braking horizon.
            # These candidates come last; ordinary motion prefers the full
            # rolling horizon whenever a certificate exists.
            allowed = np.concatenate([allowed, np.eye(14, dtype=bool)[joints]])
        duration = durations[:, None]
        points = np.empty((len(durations), 6, 14), dtype=np.float64)
        points[:, 0] = self.start
        points[:, 1] = self.start + self.velocity * duration / 5.0
        points[:, 2] = self.start + 2.0 * self.velocity * duration / 5.0 + self.acceleration * duration**2 / 20.0
        points[:, 3:] = self.target
        velocities = 5.0 * np.diff(points, axis=1) / durations[:, None, None]
        accelerations = 4.0 * np.diff(velocities, axis=1) / durations[:, None, None]
        valid = (
            np.all(points >= self.bounds[:, 0] - 1e-12, axis=1)
            & np.all(points <= self.bounds[:, 1] + 1e-12, axis=1)
            & np.all(np.abs(velocities) <= self.velocity_limit + 1e-12, axis=1)
            & np.all(np.abs(accelerations) <= self.acceleration_limit + 1e-12, axis=1)
        ) & allowed
        accepted = np.flatnonzero(np.all(valid, axis=1))
        if not len(accepted):
            # Subdivision keeps the same curve but tightens its convex hull.
            # The original control polygon can leave a joint's allowed range
            # while the actual trajectory remains entirely inside it.
            position_points = self._subdivided_points(points, 3)
            velocity_points = self._subdivided_points(velocities, 3)
            acceleration_points = self._subdivided_points(accelerations, 3)
            valid = (
                np.all(position_points >= self.bounds[:, 0] - 1e-12, axis=1)
                & np.all(position_points <= self.bounds[:, 1] + 1e-12, axis=1)
                & np.all(np.abs(velocity_points) <= self.velocity_limit + 1e-12, axis=1)
                & np.all(np.abs(acceleration_points) <= self.acceleration_limit + 1e-12, axis=1)
            ) & allowed
            accepted = np.flatnonzero(np.all(valid, axis=1))
        # Near a joint limit, a safe braking/reversal curve can have a tiny
        # negative control-hull excursion even after depth-three subdivision.
        # Refine only unresolved joints; do not relax any physical bound.
        for depth in (5, 7):
            unresolved = np.flatnonzero(~np.any(valid, axis=0))
            if not len(unresolved):
                break
            position_points = self._subdivided_points(points[:, :, unresolved], depth)
            velocity_points = self._subdivided_points(velocities[:, :, unresolved], depth)
            acceleration_points = self._subdivided_points(accelerations[:, :, unresolved], depth)
            valid[:, unresolved] = (
                np.all(position_points >= self.bounds[unresolved, 0] - 1e-12, axis=1)
                & np.all(position_points <= self.bounds[unresolved, 1] + 1e-12, axis=1)
                & np.all(np.abs(velocity_points) <= self.velocity_limit[unresolved] + 1e-12, axis=1)
                & np.all(np.abs(acceleration_points) <= self.acceleration_limit[unresolved] + 1e-12, axis=1)
            ) & allowed[:, unresolved]
        unresolved = ~np.any(valid, axis=0)
        stops = None
        if np.any(unresolved):
            if self.retarget_failure_policy == "raise":
                indices = np.flatnonzero(unresolved).tolist()
                raise ValueError(
                    f"No certified continuous playback within the 10-second horizon; unresolved joint indices={indices}"
                )
            stops = self._finish_stops(previous, previous_remaining, unresolved)
            valid[:, unresolved] = True
        accepted = np.flatnonzero(np.all(valid, axis=1))
        # A joint near a limit may have to brake sooner than a distant joint can
        # finish. Their certified durations need not coincide. Prefer a common
        # duration when possible, otherwise select one certificate per joint.
        indices = np.full(14, accepted[0]) if len(accepted) else np.argmax(valid, axis=0)
        self.joint_durations = durations[indices].copy()
        self.duration = float(np.max(self.joint_durations))
        self._points = points[indices, :, np.arange(14)].T.copy()
        self._velocities = velocities[indices, :, np.arange(14)].T.copy()
        self._accelerations = accelerations[indices, :, np.arange(14)].T.copy()
        if stops is not None:
            joints = np.flatnonzero(unresolved)
            stop_points, stop_durations = stops
            self.target[joints] = previous.target[joints]
            self.joint_durations[joints] = stop_durations
            self._points[:, joints] = stop_points
            self._velocities[:, joints] = 5.0 * np.diff(stop_points, axis=0) / stop_durations
            self._accelerations[:, joints] = 4.0 * np.diff(self._velocities[:, joints], axis=0) / stop_durations
            self.duration = float(np.max(self.joint_durations))
            self.deferred_joints = unresolved.copy()

    def _finish_stops(self, previous, previous_remaining, joints):
        """Return the remaining certified stop curves for unresolved joints."""
        if previous is None or previous_remaining is None:
            raise ValueError("No previous certified playback is available for unresolved joints")
        remaining = self._vector(previous_remaining, "previous remaining duration")[joints]
        if np.any(remaining <= 1e-9):
            raise ValueError("Previous certified playback has no remaining stop for unresolved joints")
        u = 1.0 - remaining / previous.joint_durations[joints]
        return self._right_split(previous._points[:, joints], u), remaining

    @staticmethod
    def _right_split(points, u):
        """Return control points for each curve restricted to ``[u, 1]``."""
        work = np.asarray(points, dtype=np.float64).copy()
        right = np.empty_like(work)
        degree = len(work) - 1
        right[degree] = work[degree]
        for level in range(degree):
            work = (1.0 - u) * work[:-1] + u * work[1:]
            right[degree - level - 1] = work[-1]
        return right

    @staticmethod
    @lru_cache(maxsize=12)
    def _subdivision_matrix(degree, depth):
        left = np.zeros((degree + 1, degree + 1))
        right = np.zeros_like(left)
        for i in range(degree + 1):
            for j in range(i + 1):
                left[i, j] = math.comb(i, j) / 2.0**i
            for j in range(i, degree + 1):
                right[i, j] = math.comb(degree - i, j - i) / 2.0 ** (degree - i)
        matrices = [np.eye(degree + 1)]
        for _ in range(depth):
            matrices = [side @ matrix for matrix in matrices for side in (left, right)]
        return np.concatenate(matrices, axis=0)

    @classmethod
    def _subdivided_points(cls, points, depth):
        matrix = cls._subdivision_matrix(points.shape[1] - 1, depth)
        return (points.transpose(0, 2, 1) @ matrix.T).transpose(0, 2, 1)

    @staticmethod
    def _vector(value, name):
        vector = np.asarray(value, dtype=np.float64).copy()
        if vector.shape != (14,) or not np.isfinite(vector).all():
            raise ValueError(f"Playback {name} must be a finite 14-dimensional vector")
        return vector

    @staticmethod
    def _evaluate(points, u):
        degree = len(points) - 1
        weights = np.array([math.comb(degree, k) * u**k * (1.0 - u) ** (degree - k) for k in range(degree + 1)])
        return np.sum(weights * points, axis=0)

    def state(self, now):
        """Return commanded position, velocity and acceleration at ``now``."""
        if not np.isfinite(now):
            raise ValueError("Playback sample time must be finite")
        elapsed = now - self.start_time
        if elapsed <= 0.0:
            return self.start.copy(), self.velocity.copy(), self.acceleration.copy()
        if elapsed >= self.duration:
            return self.target.copy(), np.zeros(14), np.zeros(14)
        u = np.minimum(elapsed / self.joint_durations, 1.0)
        return tuple(self._evaluate(points, u) for points in (self._points, self._velocities, self._accelerations))

    def sample(self, now):
        """Return ``(absolute_target, finished)`` as in legacy playback."""
        position, _, _ = self.state(now)
        return position, now - self.start_time >= self.duration
