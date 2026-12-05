"""I2RT adapter for the vendored deploy-anything measured motion monitor."""
import threading
import time

import numpy as np

from .playback.measured_motion import MeasuredMotionMonitor


class YAMMotionMonitor:
    def __init__(self, robot):
        self.robot = robot
        self.check = MeasuredMotionMonitor()
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.command = None
        self.latest = None
        self.fault = None
        self.thread = threading.Thread(target=self._run, name='yam-feedback-monitor', daemon=True)

    def snapshot(self):
        values = [[], [], [], []]
        for arm in self.robot.arms:
            if not arm._server_thread.is_alive():
                raise RuntimeError('YAM SDK feedback thread stopped')
            with arm._state_lock:
                state = arm._joint_state
                parts = (state.pos.copy(), state.vel.copy(), state.eff.copy(), [float(state.timestamp)] * 7)
            # This client's gripper convention is already the SDK convention.
            for dest, part in zip(values, parts):
                dest.extend(part)
        return tuple(np.asarray(v, dtype=float) for v in values)

    def _run(self):
        while not self.stop.is_set():
            try:
                q, v, effort, stamps = self.snapshot()
                with self.lock:
                    self.latest = dict(position=q, velocity=v, effort=effort, feedback_wall_time=stamps)
                    fault = self.check.evaluate(q, v, effort, stamps, self.command,
                                                now=time.monotonic(), wall_time=time.time())
                if fault is not None:
                    self.trip(str(fault))
                    return
            except Exception as exc:
                self.trip(f'feedback_monitor_error: {exc}')
                return
            self.stop.wait(.002)

    def trip(self, reason):
        # Identical response to deploy-anything: zero stiffness with gravity
        # compensation and SDK damping, latched until the hardware is restarted.
        with self.lock:
            self.fault = reason
            for arm in self.robot.arms:
                try:
                    arm.command_joint_state(dict(pos=np.zeros(7), vel=np.zeros(7),
                                                 kp=np.zeros(7), kd=arm._kd.copy()))
                except Exception as exc:
                    self.fault += f'; damping failed: {exc}'

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        if self.thread.is_alive():
            raise RuntimeError('Feedback monitor did not stop; refusing concurrent motor cleanup')


def configure_deployment_gains(arms):
    """Match the tonghe/voice-io hardware profile; preserve SDK gravity model."""
    kp = np.array([80., 80., 80., 10., 10., 10., 10.])
    kd = np.array([5., 5., 5., 1.5, 1.5, 1.5, .5])
    for arm in arms:
        arm.update_kp_kd(kp.copy(), kd.copy())
        # SDK caches the force conversion and kp; rebuild rather than mutate
        # max_force. This is the same operation as deploy-anything's setup.
        with arm._state_lock:
            old = arm._gripper_force_limiter
            if old is None:
                raise RuntimeError('Deployment profile requires an SDK gripper force limiter')
            arm._gripper_force_limiter = type(old)(
                max_force=20., gripper_type=arm._gripper_type, arm_type=arm._arm_type,
                kp=float(kp[arm._gripper_index]), average_torque_window=.02)
            arm._limit_gripper_force = 20.
