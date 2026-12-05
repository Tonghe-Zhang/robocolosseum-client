"""Fixed-time joint-space FOH with immutable, prepared chunk lookahead."""

from collections import deque

import numpy as np

from .fixed_target_playback import (
    FixedTargetPlayback,
    StationaryTargetPlayback,
)


class LinearChunkPlayback:
    ARM_SLICES = (slice(0, 6), slice(7, 13))

    def __init__(self, period, bounds, start, now, *, recovery=False, speed=1.0):
        self.period = float(period)
        self.speed = float(speed)
        if not np.isfinite(self.speed) or not 0.25 <= self.speed <= 1:
            raise ValueError("FOH speed must be between 0.25 and 1")
        self.bounds = np.asarray(bounds, dtype=float)
        self.position = np.asarray(start, dtype=float).copy()
        if not np.isfinite(self.period) or self.period <= 0:
            raise ValueError("FOH period must be finite and positive")
        if self.bounds.shape != (14, 2) or np.isnan(self.bounds).any() or np.any(self.bounds[:, 0] > self.bounds[:, 1]):
            raise ValueError("FOH bounds must have ordered shape (14, 2)")
        if self.position.shape != (14,) or not np.isfinite(self.position).all() or not np.isfinite(now):
            raise ValueError("FOH initial state and time must be finite")
        self.queue = deque()
        self.events = deque()
        self.active = None
        self.ramp = None
        self.row = 0
        self.deadline = None
        self.segment = None
        self.segment_end_time = None
        self.arm_stops = [None, None]
        self.extrapolating = False
        self.connected = False
        self.last_identity = 0.0
        self.underflows = 0
        self.last_time = now
        self.started_once = recovery
        self.paused = False
        self.recovery_segment = None

    def pause(self):
        """Freeze at the last sampled command, including an unfinished segment."""
        self.paused = True

    def resume(self, now):
        """Shift the playback clock so the first resumed sample is unchanged."""
        if not self.paused:
            return
        if not np.isfinite(now) or now < self.last_time:
            raise ValueError("FOH resume time must be monotonic")
        shift = now - self.last_time
        if self.deadline is not None:
            self.deadline += shift
        if self.segment is not None:
            a, b, start = self.segment
            self.segment = (a, b, start + shift)
            self.segment_end_time += shift
        if self.recovery_segment is not None:
            a, b, start = self.recovery_segment
            self.recovery_segment = (a, b, start + shift)
        if self.ramp is not None:
            self.ramp.start_time += shift
        for motion in self.arm_stops:
            if motion is not None:
                motion.start_time += shift
        self.queue = deque((identity, targets, ready + shift, arms) for identity, targets, ready, arms in self.queue)
        self.last_time = now
        self.paused = False

    def enqueue(self, identity, targets, ready_at, *, stationary_arms=(False, False)):
        targets = np.array(targets, dtype=float, copy=True)
        if not np.isfinite(identity) or identity <= self.last_identity:
            raise ValueError("FOH chunk identities must increase")
        if targets.ndim != 2 or targets.shape[1] != 14 or len(targets) < 2 or not np.isfinite(targets).all():
            raise ValueError("FOH requires finite (horizon, 14) joint targets")
        if not np.isfinite(ready_at):
            raise ValueError("FOH readiness time must be finite")
        if np.any(targets < self.bounds[:, 0] - 1e-9) or np.any(targets > self.bounds[:, 1] + 1e-9):
            raise ValueError("FOH endpoint outside joint limits")
        if len(self.queue) >= (2 if self.paused else 1):
            raise ValueError("FOH lookahead queue overflow")
        arms = np.asarray(stationary_arms)
        if arms.shape != (2,) or arms.dtype != np.bool_ or np.count_nonzero(arms) > 1:
            raise ValueError("stationary_arms must contain two booleans with at most one held arm")
        self.queue.append((identity, targets, ready_at, arms.copy()))
        self.last_identity = identity

    def _reference_state(self, now):
        position = self.position.copy()
        velocity = np.zeros(14)
        acceleration = np.zeros(14)
        if self.segment is not None:
            start, end, begin = self.segment
            duration = self.segment_end_time - begin
            fraction = np.clip((now - begin) / duration, 0.0, 1.0)
            raw = start + fraction * (end - start)
            position = np.clip(raw, self.bounds[:, 0], self.bounds[:, 1])
            if now <= self.segment_end_time:
                velocity = (end - start) / duration
                velocity[(raw < self.bounds[:, 0]) | (raw > self.bounds[:, 1])] = 0.0
        for arm, motion in enumerate(self.arm_stops):
            if motion is not None:
                indices = self.ARM_SLICES[arm]
                q, v, a = motion.state(now)
                position[indices], velocity[indices], acceleration[indices] = q, v, a
        return position, velocity, acceleration

    def _arm_modes(self, arms, now):
        position, velocity, _ = self._reference_state(now)
        released = []
        for arm, stationary in enumerate(arms):
            if stationary and self.arm_stops[arm] is None:
                indices = self.ARM_SLICES[arm]
                self.arm_stops[arm] = StationaryTargetPlayback(
                    position[indices],
                    velocity[indices],
                    2 * self.period,
                    now,
                    self.bounds[indices],
                )
            elif not stationary and self.arm_stops[arm] is not None:
                self.arm_stops[arm] = None
                released.append(arm)
        return position, released

    def _start(self, now):
        self.started_once = True
        self.active = self.queue.popleft()
        self.row = 0
        self.deadline = now + self.period
        self.events.append((self.active[0], 0, len(self.active[1]), now))
        self._select_segment(now)

    def _select_segment(self, start_time):
        _, targets, _, arms = self.active
        start = targets[self.row].copy()
        self.extrapolating = False
        self.connected = False
        if self.row + 1 < len(targets):
            end = targets[self.row + 1]
        elif self.queue and self.queue[0][2] <= start_time:
            end = self.queue[0][1][0]
            arms = self.queue[0][3]
            self.connected = True
        else:
            # Continue the preceding joint slope for one final interval.
            end = start + (start - targets[self.row - 1])
            self.extrapolating = True
            self.underflows += 1
        # The successor contributes its first knot in this transition interval.
        position, released = self._arm_modes(arms, start_time)
        for arm in released:
            start[self.ARM_SLICES[arm]] = position[self.ARM_SLICES[arm]]
        self.segment = (start.copy(), end.copy(), start_time)
        self.segment_end_time = self.deadline

    def _accept_late_lookahead(self, now):
        if not self.extrapolating or not self.queue or self.queue[0][2] > now or now >= self.deadline:
            return
        start, end, begin = self.segment
        fraction = (now - begin) / (self.deadline - begin)
        position = np.clip(start + fraction * (end - start), self.bounds[:, 0], self.bounds[:, 1])
        actual, released = self._arm_modes(self.queue[0][3], now)
        for arm in released:
            position[self.ARM_SLICES[arm]] = actual[self.ARM_SLICES[arm]]
        self.segment = (position, self.queue[0][1][0].copy(), now)
        self.segment_end_time = self.deadline
        self.extrapolating = False
        self.connected = True

    def sample(self, now):
        if self.paused:
            return self.position.copy()
        self._sample(now)
        for arm, motion in enumerate(self.arm_stops):
            if motion is not None:
                indices = self.ARM_SLICES[arm]
                self.position[indices] = motion.state(now)[0]
        return self.position.copy()

    def _sample(self, now):
        if not np.isfinite(now) or now < self.last_time:
            raise ValueError("FOH sampling time must be monotonic")
        self.last_time = now
        if self.active is None:
            if not self.queue:
                return self.position.copy()
            if self.recovery_segment is None and self.ramp is None:
                # Apply the arm override before startup or recovery begins.
                # The shared ramp retains its original targets and timing.
                self._arm_modes(self.queue[0][3], now)
            target = self.queue[0][1][0].copy()
            if self.started_once:
                if self.recovery_segment is None:
                    self.recovery_segment = (self.position.copy(), target, now)
                start, target, begin = self.recovery_segment
                fraction = np.clip((now - begin) / self.period, 0.0, 1.0)
                self.position = start + fraction * (target - start)
                if now < begin + self.period:
                    return self.position.copy()
                self.recovery_segment = None
                self._start(begin + self.period)
            else:
                if self.ramp is None:
                    # Initial conversation bootstrap may start far from q0.
                    # It precedes the phase clock and keeps bounded startup.
                    self.ramp = FixedTargetPlayback(
                        self.position,
                        target,
                        self.period * self.speed,
                        self.speed,
                        now,
                    )
                self.position, finished = self.ramp.sample(now)
                if not finished:
                    return self.position.copy()
                self.ramp = None
                self._start(now)
        while now >= self.deadline:
            boundary = self.deadline
            self.position = np.clip(self.segment[1], self.bounds[:, 0], self.bounds[:, 1])
            self.row += 1
            self.events.append((self.active[0], self.row, len(self.active[1]), boundary))
            if self.row == len(self.active[1]):
                crossed = self.connected
                self.active = None
                if crossed:
                    self._start(boundary)
                else:
                    # Stop extrapolating at the deadline. A later chunk uses
                    # the ordinary recovery blend from this held command.
                    return self.position.copy()
            else:
                self.deadline = boundary + self.period
                self._select_segment(boundary)
        self._accept_late_lookahead(now)
        start, end, begin = self.segment
        fraction = np.clip((now - begin) / (self.deadline - begin), 0.0, 1.0)
        self.position = np.clip(start + fraction * (end - start), self.bounds[:, 0], self.bounds[:, 1])
        return self.position.copy()
