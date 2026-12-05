"""YAM chunk playback isolated from camera reads and inference waits.

The vendored playback clock consumes 30 Hz knots; the worker sends 200 Hz
joint PD setpoints. There is at most one queued chunk and one inference request.
"""
import asyncio
import contextlib
import logging
import queue
import select
import sys
import threading
import time

import numpy as np

from .playback.linear_chunk_playback import LinearChunkPlayback
from .robot_runner import action_chunk, protobuf_observation

log = logging.getLogger(__name__)


class PlaybackWorker:
    def __init__(self, robot, stopped, *, hz=200, trace=None):
        self.robot, self.stopped = robot, stopped
        self.trace = trace
        self.dt = 1 / hz
        left, right = robot._read_positions()
        bounds = np.column_stack((np.r_[robot.low[:6], 0, robot.low[6:], 0],
                                  np.r_[robot.high[:6], 1, robot.high[6:], 1]))
        self.playback = LinearChunkPlayback(1 / 30, bounds, np.r_[left, right], time.monotonic())
        self.lock = threading.Lock()
        self.quit = threading.Event()
        self.events = queue.SimpleQueue()
        self.error = None
        self.thread = threading.Thread(target=self._run, name='yam-linear-playback', daemon=True)

    def enqueue(self, identity, targets, stationary_arms=(False, False)):
        # Validate complete chunks before accepting any of their commands.
        targets = np.array([self.robot._validated_action(row, policy=True) for row in targets])
        with self.lock:
            self.playback.enqueue(identity, targets, time.monotonic(), stationary_arms=stationary_arms)

    def _run(self):
        tick = time.monotonic()
        last_warning = -float('inf')
        try:
            while not self.quit.is_set() and not self.stopped():
                now = time.monotonic()
                if now - tick > self.dt and now - last_warning > 1:
                    log.warning('YAM playback deadline missed by %.1f ms', (now - tick) * 1000)
                    last_warning = now
                with self.lock:
                    target = self.playback.sample(now)
                    events = list(self.playback.events)
                    self.playback.events.clear()
                # Absolute bounds are checked by _send_action. The independent
                # feedback monitor replaces per-command tracking-gap clipping.
                if self.quit.is_set() or self.stopped():
                    break
                self.robot._send_action(target)
                if self.trace is not None:
                    monitor = getattr(self.robot, '_linear_monitor', None)
                    snapshot = getattr(monitor, 'latest', None)
                    self.trace.emit('command', target=target,
                        feedback=snapshot, tick_late_ms=max(0, now-tick)*1000,
                        chunk=None if self.playback.active is None else self.playback.active[0],
                        row=self.playback.row, underflows=self.playback.underflows,
                        holding=self.playback.active is None and not self.playback.queue)
                for event in events:
                    self.events.put(event)
                tick += self.dt
                if tick < time.monotonic():
                    tick = time.monotonic() + self.dt  # Never burst stale ticks.
                self.quit.wait(max(0, tick - time.monotonic()))
        except BaseException as exc:
            self.error = exc
        finally:
            self.quit.set()

    def close(self):
        self.quit.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError('YAM playback did not stop; do not start another controller')
        if self.error is not None:
            raise self.error


async def run_linear_trial(*, robot, client, config, task, robot_call, read_observation,
                           stopped, recorder, roboeval, event, local_mode, deadline, trace_path=None):
    if robot.action_space_name != 'joint_position' or robot.action_dim != 14:
        raise ValueError('Linear playback requires 14-D YAM joint positions')
    if client.model.get('control_hz', config.control_hz) != 30:
        raise ValueError('Linear playback requires a 30 Hz policy')
    await robot_call(robot.enable_linear_monitor)
    if getattr(robot, 'depth_role', None) is not None:
        raise ValueError('Linear playback currently supports RGB cameras only')
    # Reuse the existing single-owner acquisition cache, without recording.
    # RoboEval cameras already have this wrapper and must not be wrapped twice.
    from .roboeval_camera import ContinuousCamera
    for name, camera in getattr(robot, 'cameras', {}).items():
        if not isinstance(camera, ContinuousCamera):
            robot.cameras[name] = ContinuousCamera(camera, name, None)
        await robot_call(robot.cameras[name].read)  # Warm before starting control.
    stop = threading.Event()
    worker = await robot_call(PlaybackWorker, robot, lambda: stop.is_set() or stopped())
    from .control_trace import ControlTrace
    trace = ControlTrace(trace_path) if trace_path is not None else None
    worker.trace = trace
    pending = None
    plans = {}
    submitted = 0
    completed = 0
    identity = 0
    terminal = False

    async def request(step):
        begin = time.monotonic()
        current = await robot_call(read_observation, robot, step, 'chunk_start')
        captured = time.monotonic()
        observation = await asyncio.to_thread(
            protobuf_observation, current, instruction=task['instruction'], control_step=step,
            image_encoding='raw' if local_mode else config.image_encoding,
            jpeg_quality=config.jpeg_quality)
        sent = time.monotonic()
        if trace is not None:
            trace.emit('request', step=step, capture_begin=begin, captured=captured,
                       send_begin=sent, joints=current.joints, gripper=current.gripper)
        plan = await client.infer(observation, deadline_ms=config.deadline_ms)
        actions = action_chunk(plan, control_step=step, expected_dim=14)
        if trace is not None:
            trace.emit('response', step=step, plan_id=plan.plan_id, actions=actions,
                       done=bool(getattr(plan, 'done', False)),
                       stationary_arms=list(getattr(plan, 'stationary_arms', ())),
                       capture_ms=(captured-begin)*1000, encode_ms=(sent-captured)*1000,
                       request_ms=(time.monotonic()-sent)*1000)
        if len(actions) < 2 and not getattr(plan, 'done', False):
            raise ValueError('Linear playback requires at least two action knots per response')
        event('inference', stamp=sent, plan_id=plan.plan_id, start_step=step,
              observation_started_monotonic_s=begin, observation_monotonic_s=captured,
              action_ready_monotonic_s=time.monotonic(), executable_prefix_length=len(actions), status='ready')
        return plan, actions, current, captured

    try:
        pending = asyncio.create_task(request(0))
        worker.thread.start()
        while completed < task['max_steps']:
            if stopped() or (deadline is not None and time.monotonic() >= deadline):
                break
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                break
            if worker.error is not None:
                raise worker.error
            if local_mode:
                await client.before_action(completed)
            if pending is not None and pending.done():
                plan, actions, current, captured = pending.result()
                pending = None
                if getattr(plan, 'done', False):
                    terminal = True
                    # Drain already accepted commands; never execute terminal zeros.
                    continue
                identity += 1
                plans[identity] = (plan, actions, current, captured, submitted)
                # Refuse partial chunks rather than execute beyond the trial limit.
                if submitted + len(actions) > task['max_steps']:
                    break
                submitted += len(actions)
                terminal = bool(getattr(plan, 'done', False))
                if roboeval is not None:
                    roboeval.plan(plan, action_space='joint_position', executable_length=len(actions))
                worker.enqueue(identity, actions, tuple(getattr(plan, 'stationary_arms', ())) or (False, False))
            while not worker.events.empty():
                chunk, row, count, stamp = worker.events.get_nowait()
                if trace is not None:
                    trace.emit('playback', chunk=chunk, row=row, count=count, boundary=stamp)
                plan, actions, current, captured, first_step = plans[chunk]
                if row == count:
                    completed = max(completed, first_step + count)
                    del plans[chunk]
                    continue
                if roboeval is not None:
                    roboeval.select(plan.plan_id, row, first_step + row)
                if recorder is not None:
                    # Record the observation actually used, not a blocking camera
                    # capture on every command tick. Continuous RoboEval captures
                    # actual 200 Hz sent targets independently in YAM._send_action.
                    recorder.add(current, actions[row], captured_at=captured)
                if row == 0 and pending is None and not terminal and submitted < task['max_steps']:
                    pending = asyncio.create_task(request(submitted))
            if terminal and completed >= submitted:
                break
            await asyncio.sleep(.002)
        return completed
    finally:
        # Stop commands BEFORE cancellation/network cleanup or homing. SDK keeps
        # its last target; this does not disable motor support.
        stop.set()
        try:
            await asyncio.to_thread(worker.close)
        finally:
            if pending is not None:
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending

            if trace is not None:
                await asyncio.to_thread(trace.close)
