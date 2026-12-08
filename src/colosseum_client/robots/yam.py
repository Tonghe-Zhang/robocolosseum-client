"""Bimanual I2RT YAM / LINEAR_4310 and three RealSense cameras.

Actions: left six radians, left normalized gripper, right six radians, right
normalized gripper. Observations keep twelve joints and two grippers separate.
SDK close releases motor torque; it is not a powered position hold.
"""
import asyncio
import json
import logging
import select
import sys
import time
import threading

import numpy as np

from ..robot_interface import Robot, RobotObservation

log = logging.getLogger(__name__)
CAMERAS = ('head_image', 'left_image', 'right_image')
_CONTROL_JOIN_TIMEOUT = 5.0
_GRIPPER_LOG_INTERVAL = 1.0
_GRIPPER_STARTUP_TOLERANCE_RAD = .02


def _bounds_error(message):
    log.error('%s', message)
    raise ValueError(message)


def _joint_bounds_details(values, low, high):
    return '; '.join(
        f'{"left" if i < 6 else "right"}_joint{i % 6 + 1}: '
        f'value={values[i]:.6f}, low={low[i]:.6f}, high={high[i]:.6f}'
        for i in np.flatnonzero((values < low) | (values > high)))


def _close_arm(arm):
    """Let I2RT stop its robot loop, then join CAN workers before socket close.

    The pinned I2RT DMChain discards its worker handle. Discover only workers
    bound to this chain; do not change the SDK globally or other arms' threads.
    """
    chain = getattr(arm, 'motor_chain', None)
    interface = getattr(chain, 'motor_interface', None)
    if interface is None:
        arm.close()
        return
    workers = [t for t in threading.enumerate()
               if getattr(getattr(t, '_target', None), '__self__', None) is chain]
    original_close = interface.close

    def close_after_workers():
        chain.running = False
        pending = []
        for worker in workers:
            if worker is not threading.current_thread():
                worker.join(timeout=_CONTROL_JOIN_TIMEOUT)
            if worker.is_alive():
                pending.append(worker.name)
        # Always attempt SDK motor/socket shutdown, even after a join timeout.
        # A timeout remains a reported failure, never a successful teardown.
        original_close()
        if pending:
            raise RuntimeError(f'I2RT CAN workers did not stop before shutdown: {pending}')

    interface.close = close_after_workers
    try:
        arm.close()
    finally:
        interface.close = original_close


def _vector(value, size, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must contain {size} finite values')
    return result.copy()


def _rebase_gripper_limits(arm, limits):
    """Change only the gripper mapping while startup gripper control is passive.

    I2RT stores the limits in both JointMapper and the final target clipper.
    Update both and refresh normalized feedback atomically with its robot loop.
    Motor offsets, directions and arm control parameters remain unchanged.
    """
    from i2rt.robots.utils import JointMapper
    mapper = JointMapper(index_range_map={6: limits}, total_dofs=7)
    with arm._command_lock, arm._state_lock:
        if (arm._gripper_index != 6 or len(arm.motor_chain) != 7
                or any(getattr(arm._commands, name)[6] != 0
                       for name in ('kp', 'kd', 'torques'))):
            raise RuntimeError('Cannot rebase gripper calibration while gripper control is active')
        states = arm.motor_chain.read_states()
        if len(states) != 7 or states[6].id != 7:
            raise RuntimeError('Unexpected I2RT motor order during gripper calibration rebase')
        arm._gripper_limits = limits.copy()
        arm.remapper = mapper
        arm._joint_state = arm._motor_state_to_joint_state(states)
        arm._commands.pos[6] = states[6].pos
        arm._last_gripper_command_qpos = states[6].pos
        # Discard any startup limiter target computed using the old mapping.
        arm._gripper_force_limiter._gripper_adjusted_qpos = None
        arm._gripper_force_limiter._is_clogged = False


def _open_arm(channel, gripper_limits, *, calibration_offset=None):
    try:
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import GripperType
    except ImportError as exc:
        raise RuntimeError('Install I2RT in the Client environment; see docs/yam.md') from exc
    # Do not let the SDK immediately hold a gripper pose in the wrong calibrated
    # coordinate range. Gravity-compensation startup leaves gripper PD gains zero.
    arm = get_yam_robot(channel=channel, gripper_type=GripperType.LINEAR_4310,
                        gripper_limits_override=gripper_limits,
                        zero_gravity_mode=True)
    try:
        chain = arm.motor_chain
        calibrated = _vector(gripper_limits, 2, 'gripper_limits')
        limits = calibrated.copy()
        offsets = _vector(chain.motor_offset, 7, 'I2RT motor_offset')
        directions = _vector(chain.motor_direction, 7, 'I2RT motor_direction')
        if calibration_offset is not None:
            if directions[6] not in (-1, 1):
                raise RuntimeError('Gripper motor direction must be +1 or -1')
            # SDK q = (raw - offset) * direction. Preserve raw physical endpoints.
            shift = (calibration_offset - offsets[6]) * directions[6]
            # The motor's raw frame can itself come up one full turn away after
            # a power cycle, so the recorded offset alone is ambiguous by 2*pi.
            # Gripper travel is under one turn: at most one whole-turn shift can
            # contain the measured position. Anything else still fails below.
            position = float(next(s for s in chain.read_states() if s.id == 7).pos)
            span = [min(calibrated) - _GRIPPER_STARTUP_TOLERANCE_RAD,
                    max(calibrated) + _GRIPPER_STARTUP_TOLERANCE_RAD]
            if span[1] - span[0] < 2 * np.pi and not span[0] <= position - shift <= span[1]:
                turns = [k for k in (-2, -1, 1, 2)
                         if span[0] <= position - shift - 2 * np.pi * k <= span[1]]
                if len(turns) == 1:
                    log.warning('YAM %s gripper calibration shifted by %+d turn(s) to match startup position',
                                channel, turns[0])
                    shift += 2 * np.pi * turns[0]
            limits += shift
            if not np.isfinite(limits).all() or limits[0] == limits[1]:
                raise ValueError('Invalid rebased gripper limits')
            if shift != 0:
                _rebase_gripper_limits(arm, limits)
        state = next(s for s in chain.read_states() if s.id == 7)
        measured = float(state.pos)  # SDK direction/offset-adjusted radians.
        current = _vector(arm.get_joint_pos(), 7, 'I2RT startup joint position')
        print(json.dumps({
            'event': 'yam_gripper_startup', 'channel': channel, 'motor_id': 7,
            'calibrated_closed_rad': float(calibrated[0]),
            'calibrated_open_rad': float(calibrated[1]),
            'calibration_offset_rad': calibration_offset,
            'effective_closed_rad': float(limits[0]),
            'effective_open_rad': float(limits[1]),
            'measured_position_rad': measured,
            'measured_normalized': float(current[6]),
            'motor_offset_rad': float(offsets[6]),
            'motor_direction': float(directions[6]),
            'chain_running': bool(chain.running),
        }, allow_nan=False), flush=True)
        low, high = min(limits), max(limits)
        # Check both cached representations before granting position control.
        mapped = limits[0] + current[6] * (limits[1] - limits[0])
        if not chain.running or any(
            not np.isfinite(p) or p < low - _GRIPPER_STARTUP_TOLERANCE_RAD
            or p > high + _GRIPPER_STARTUP_TOLERANCE_RAD for p in (measured, mapped)
        ):
            raise RuntimeError(
                f'YAM {channel} gripper startup mismatch; position hold NOT enabled: '
                f'measured={measured:.9g}, calibrated=[{limits[0]:.9g}, {limits[1]:.9g}], '
                f'motor_offset={offsets[6]:.9g}, normalized={current[6]:.9g}. '
                'Check calibration and startup coordinates; do not widen limits to bypass this check.')
        current[6] = np.clip(current[6], 0, 1)
        arm.command_joint_pos(current)
        return arm
    except BaseException:
        try:
            _close_arm(arm)
        except Exception:
            log.exception('YAM startup validation cleanup failed on %s', channel)
        raise


class _RealSenseCamera:
    """One RealSense color stream; with ``depth`` also its depth, aligned to color.

    Depth (metres, 0 = no reading) and the color intrinsics are only sent to
    the local Policy Server; recordings and uploads stay RGB.
    """

    def __init__(self, serial, timeout_ms, depth=False, *, continuous=False, width=640, height=480):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError('Install colosseum-client[yam] for RealSense cameras') from exc
        self.pipeline, self.timeout_ms = rs.pipeline(), timeout_ms
        self.depth = depth
        self.align = self.depth_scale = self.intrinsics = self._depth_m = None
        settings = rs.config()
        settings.enable_device(str(serial))
        settings.enable_stream(rs.stream.color, width, height, rs.format.rgb8, 30)
        if depth:
            settings.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        try:
            self.profile = profile = self.pipeline.start(settings)
            if depth:
                # Each depth pixel then indexes the same color pixel; images are
                # sent at native color resolution, so intrinsics need no scaling.
                self.align = rs.align(rs.stream.color)
                self.depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
                k = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                self.intrinsics = np.array([[k.fx, 0.0, k.ppx], [0.0, k.fy, k.ppy], [0.0, 0.0, 1.0]],
                                           dtype=np.float32)
            if continuous:
                actual = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
                if (actual.width(), actual.height(), actual.fps()) != (width, height, 30):
                    raise RuntimeError('Camera did not open at the requested native resolution and 30 FPS')
        except BaseException:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            raise

    def read(self):
        frames = self.pipeline.wait_for_frames(self.timeout_ms)
        if self.depth:
            frames = self.align.process(frames)
        frame = frames.get_color_frame()
        if not frame:
            raise RuntimeError('YAM camera returned no color frame')
        if self.depth:
            depth = frames.get_depth_frame()
            if not depth:
                raise RuntimeError('YAM depth camera returned no depth frame')
            # Keep the depth of this same frameset for read_depth().
            self._depth_m = (np.asanyarray(depth.get_data()).astype(np.float32)
                             * np.float32(self.depth_scale))
        return np.asanyarray(frame.get_data()).copy()

    def read_depth(self):
        """Return (H x W float32 metres, 3 x 3 intrinsics) from the last read() frameset."""
        if self._depth_m is None:
            raise RuntimeError('YAM depth is unavailable before the first camera read')
        return np.ascontiguousarray(self._depth_m), self.intrinsics.copy()

    def read_frame(self):
        frame = self.pipeline.wait_for_frames(self.timeout_ms).get_color_frame()
        if not frame:
            raise RuntimeError('YAM camera returned no color frame')
        return dict(pixels=np.asanyarray(frame.get_data()).copy(),
            source_frame_number=int(frame.get_frame_number()),
            source_timestamp_ms=float(frame.get_timestamp()),
            source_timestamp_domain=str(frame.get_frame_timestamp_domain()),
            received_monotonic_s=time.monotonic())

    def calibration(self):
        import pyrealsense2 as rs
        stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        values = stream.get_intrinsics()
        return dict(width=values.width, height=values.height, fx=values.fx, fy=values.fy,
                    ppx=values.ppx, ppy=values.ppy, distortion_model=str(values.model),
                    distortion_coefficients=list(values.coeffs))

    def factory_extrinsics(self):
        return self._factory_extrinsics

    def cache_factory_calibration(self):
        import pyrealsense2 as rs
        from ..roboeval_calibration import factory_extrinsics
        self._factory_extrinsics = factory_extrinsics(self.profile.get_device(),
            self.profile.get_stream(rs.stream.color), rs)

    def close(self):
        self.pipeline.stop()


class YAMRobot(Robot):
    joint_count = 12
    has_gripper = True
    action_dim = 14
    action_space_name = 'joint_position'
    roboeval_arm_ids = ('left', 'right')

    def __init__(self, config, *, depth=False):
        if depth and getattr(config, 'roboeval_state_hz', 0):
            raise ValueError('Continuous RoboEval RGB capture cannot be combined with depth inference')
        settings = dict(config.adapter_config)
        allowed = {'left_channel', 'right_channel', 'left_gripper_limits',
                   'right_gripper_limits', 'joint_low', 'joint_high',
                   'left_gripper_calibration_offset', 'right_gripper_calibration_offset',
                   'joint_max_step', 'joint_step_mode', 'joint_limit_mode', 'joint_limit_margin', 'gripper_max_step',
                   'capture_width', 'capture_height', 'playback_mode', 'zero_position_tolerance', 'camera_timeout_ms', 'depth_camera', 'startup_joint_position', 'open_grippers_after_home'}
        if settings.keys() - allowed:
            raise ValueError(f'Unknown YAM settings: {sorted(settings.keys() - allowed)}')
        # Only a Policy Server that asks for depth (CaP-X models) turns it on.
        self.depth_role = settings.get('depth_camera', 'head_image') if depth else None
        if depth and self.depth_role not in CAMERAS:
            raise ValueError(f'adapter_config.depth_camera must be one of {", ".join(CAMERAS)}')
        self.low = _vector(settings.get('joint_low'), 12, 'joint_low')
        self.high = _vector(settings.get('joint_high'), 12, 'joint_high')
        self.max_step = _vector(settings.get('joint_max_step'), 12, 'joint_max_step')
        self.playback_mode = settings.get('playback_mode', 'legacy')
        if self.playback_mode not in ('legacy', 'linear'):
            raise ValueError('playback_mode must be legacy or linear')
        self.joint_step_mode = settings.get('joint_step_mode', 'reject')
        tolerance = settings.get('zero_position_tolerance', .05)
        if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
                or not np.isfinite(tolerance) or not 0 < tolerance <= .1):
            raise ValueError('zero_position_tolerance must be in (0, 0.1] radians')
        self.zero_position_tolerance = float(tolerance)
        if self.joint_step_mode not in ('reject', 'clip', 'clip_commanded', 'interpolate'):
            raise ValueError('joint_step_mode must be reject, clip, clip_commanded or interpolate')
        # clip: saturate policy targets at joint_low/high and gripper [0, 1]
        # instead of failing the trial. Measured positions stay strictly checked.
        self.joint_limit_mode = settings.get('joint_limit_mode', 'reject')
        if self.joint_limit_mode not in ('reject', 'clip'):
            raise ValueError('joint_limit_mode must be reject or clip')
        # Clip mode keeps policy targets this far inside joint_low/high, so tracking
        # overshoot or sag does not push the measured pose past the hard limit.
        margin = settings.get('joint_limit_margin', 0)
        if (isinstance(margin, bool) or not isinstance(margin, (int, float))
                or not np.isfinite(margin) or not 0 <= margin <= .2
                or np.any(self.high - self.low <= 2 * margin)):
            raise ValueError('joint_limit_margin must be in [0, 0.2] radians and narrower than each joint range')
        self.joint_limit_margin = float(margin)
        gripper_step = settings.get('gripper_max_step', .15)
        if (isinstance(gripper_step, bool) or not isinstance(gripper_step, (int, float))
                or not np.isfinite(gripper_step) or not 0 < gripper_step <= 1):
            raise ValueError('gripper_max_step must be in (0, 1]')
        self.gripper_max_step = float(gripper_step)
        # clip_commanded: last sent 14-D target; None until the first command.
        self._last_command = None
        if np.any(self.low >= self.high) or np.any(self.max_step <= 0):
            raise ValueError('YAM requires joint_low < joint_high and positive joint_max_step')
        if np.any(self.low > 0) or np.any(self.high < 0):
            raise ValueError('YAM normal finish requires zero within all joint limits')
        self.open_grippers_after_home = settings.get('open_grippers_after_home', False)
        if not isinstance(self.open_grippers_after_home, bool):
            raise ValueError('open_grippers_after_home must be boolean')
        startup = settings.get('startup_joint_position')
        self.startup_joint_position = None if startup is None else _vector(startup, 12, 'startup_joint_position')
        if self.startup_joint_position is not None and np.any(
                (self.startup_joint_position < self.low) | (self.startup_joint_position > self.high)):
            raise ValueError('startup_joint_position must be within joint limits')
        channels = [settings.get(f'{side}_channel') for side in ('left', 'right')]
        if any(not isinstance(c, str) or not c.strip() for c in channels) or channels[0] == channels[1]:
            raise ValueError('YAM requires distinct left_channel and right_channel')
        limits = [_vector(settings.get(f'{side}_gripper_limits'), 2, f'{side}_gripper_limits')
                  for side in ('left', 'right')]
        if any(v[0] == v[1] for v in limits):
            raise ValueError('Gripper limits must be distinct calibrated [closed, open] positions')
        calibration_offsets = []
        for side in ('left', 'right'):
            name = f'{side}_gripper_calibration_offset'
            value = settings.get(name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not np.isfinite(value)):
                raise ValueError(f'{name} must be finite radians or null')
            calibration_offsets.append(None if value is None else float(value))
        if set(config.cameras) != set(CAMERAS) or len(set(config.cameras.values())) != 3:
            raise ValueError('YAM requires three distinct cameras: head_image, left_image, right_image')
        if config.control_hz != 30:
            raise ValueError('MolmoAct2 YAM requires control_hz: 30')
        timeout = settings.get('camera_timeout_ms', 1000)
        if type(timeout) is not int or not 1 <= timeout <= 10000:
            raise ValueError('camera_timeout_ms must be an integer in [1, 10000]')
        capture_width = settings.get('capture_width', 640)
        capture_height = settings.get('capture_height', 480)
        if (capture_width, capture_height) not in ((640, 480), (1280, 720)):
            raise ValueError('YAM capture must be 640x480 or 1280x720')
        camera_options = {} if (capture_width, capture_height) == (640, 480) else dict(width=capture_width, height=capture_height)
        self._roboeval = None
        self._roboeval_calibration_error = None
        self._camera_serials = dict(config.cameras)
        self.arms, self.cameras, self.closed = [], {}, False
        self._telemetry_stop = threading.Event()
        self._telemetry_thread = None
        try:
            # Check cameras before enabling either arm. No automatic homing.
            for name in CAMERAS:
                self.cameras[name] = (_RealSenseCamera(config.cameras[name], timeout, depth=True, **camera_options, **({'continuous': True} if getattr(config, 'roboeval_state_hz', 0) else {}))
                                      if name == self.depth_role
                                      else _RealSenseCamera(config.cameras[name], timeout, **camera_options, **({'continuous': True} if getattr(config, 'roboeval_state_hz', 0) else {})))
                self.cameras[name].read()
                if getattr(config, "roboeval_setup", ""):
                    try:
                        self.cameras[name].cache_factory_calibration()
                    except Exception as error:
                        self._roboeval_calibration_error = error
            if self.depth_role is not None:
                self.cameras[self.depth_role].read_depth()
            for channel, calibration, offset in zip(channels, limits, calibration_offsets):
                if offset is None:
                    self.arms.append(_open_arm(channel, calibration))
                else:
                    self.arms.append(_open_arm(channel, calibration, calibration_offset=offset))
            self._read_positions()
            # Periodic gripper telemetry is disabled to keep trial output readable.
        except BaseException:
            try:
                self.close()
            except Exception:
                log.exception('YAM initialization cleanup failed')
            raise

    def get_roboeval_feedback(self):
        """Passive snapshot; uses feedback directions/offsets and the SDK mapper."""
        result = {}
        for side, arm in zip(self.roboeval_arm_ids, self.arms):
            # The chain copies a coherent feedback sweep under its own cache lock.
            # The robot state lock also covers gravity compensation and command
            # updates; waiting for it here needlessly couples recording to control.
            # The mapper is fixed after _open_arm completes startup calibration.
            snapshot = arm.motor_chain.get_feedback_snapshot()
            if snapshot['motor_ids'] != list(range(1, 8)):
                raise ValueError('Unexpected YAM motor ordering in feedback')
            q = arm.remapper.to_command_joint_pos_space(np.asarray(snapshot['position']))
            result[side] = dict(snapshot, position=q[:6], velocity=snapshot['velocity'][:6],
                                torque_nm=snapshot['torque_nm'][:6], gripper_reading=q[6],
                                 gripper_effort_nm=float(snapshot['torque_nm'][6]))
        return result

    def start_roboeval_feedback_history(self):
        started = []
        try:
            for arm in self.arms:
                arm.motor_chain.start_feedback_history()
                started.append(arm.motor_chain)
        except Exception:
            for chain in started:
                chain.stop_feedback_history()
            raise

    def get_roboeval_feedback_history(self):
        result = {}
        for side, arm in zip(self.roboeval_arm_ids, self.arms):
            batch = arm.motor_chain.drain_feedback_history()
            if batch['dropped'] or not batch['running']:
                raise RuntimeError(f'{side} feedback history lost {batch["dropped"]} sweeps or motor stopped')
            rows = []
            for snapshot in batch['rows']:
                if snapshot['motor_ids'] != list(range(1, 8)):
                    raise ValueError('Unexpected YAM motor ordering in feedback history')
                q = arm.remapper.to_command_joint_pos_space(np.asarray(snapshot['position']))
                rows.append(dict(snapshot, position=q[:6], velocity=snapshot['velocity'][:6],
                                 torque_nm=snapshot['torque_nm'][:6], gripper_reading=q[6],
                                 gripper_effort_nm=float(snapshot['torque_nm'][6])))
            result[side] = rows
        return result

    def stop_roboeval_feedback_history(self):
        for arm in self.arms:
            arm.motor_chain.stop_feedback_history()

    def roboeval_camera_metadata(self):
        if getattr(self, '_roboeval_calibration_error', None) is not None:
            raise RuntimeError('Factory camera metadata incomplete') from self._roboeval_calibration_error
        return {name: dict(serial=self._camera_serials[name], intrinsics=camera.calibration(),
                          factory_extrinsics=camera.factory_extrinsics(),
                          arm_id=name.removesuffix('_image') if name != 'head_image' else None)
                for name, camera in self.cameras.items()}

    def _print_gripper_telemetry(self):
        """Read SDK feedback caches only; never send commands or query the CAN bus.

        On a motor fault I2RT may discard the failing frame before updating its
        cache. These are last cached readings, not the fault frame's temperature.
        """
        for side, arm in zip(('left', 'right'), self.arms):
            chain = getattr(arm, 'motor_chain', None)
            if not callable(getattr(chain, 'read_states', None)):
                continue
            try:
                state = next(s for s in chain.read_states() if s.id == 7)
                running = bool(chain.running)
                print(json.dumps({
                    'event': 'yam_gripper_telemetry', 'time_unix_s': time.time(),
                    'side': side, 'channel': chain.channel, 'motor_id': 7,
                    'source': 'sdk_feedback_cache', 'chain_running': running,
                    'possibly_stale': not running,
                    'mos_temperature_c': float(state.temp_mos),
                    'rotor_temperature_c': float(state.temp_rotor),
                    'effort_nm': float(state.eff),
                    'position_rad': float(state.pos), 'velocity_rad_s': float(state.vel),
                    'cached_error_code': str(state.error_code),
                }, allow_nan=False), flush=True)
            except Exception:
                # Diagnostics must not interrupt arm control or hide its errors.
                log.warning('YAM %s gripper telemetry unavailable', side, exc_info=True)

    def _start_gripper_telemetry(self):
        if not any(callable(getattr(getattr(arm, 'motor_chain', None), 'read_states', None))
                   for arm in self.arms):
            return

        def monitor():
            while not self._telemetry_stop.is_set():
                self._print_gripper_telemetry()
                if self._telemetry_stop.wait(_GRIPPER_LOG_INTERVAL):
                    break

        self._telemetry_thread = threading.Thread(target=monitor, name='yam-gripper-telemetry',
                                                   daemon=True)
        self._telemetry_thread.start()

    def _read_positions(self):
        if self.closed:
            raise RuntimeError('YAM is closed')
        positions = []
        for side, arm in zip(('left', 'right'), self.arms):
            value = _vector(arm.get_joint_pos(), 7, 'I2RT joint position')
            # I2RT already normalizes using the calibrated closed/open limits.
            # Saturate endpoint overshoot; do not normalize a second time or
            # change measured arm joints. Copies preserve SDK-owned feedback.
            clipped = float(np.clip(value[6], 0, 1))
            if clipped != value[6]:
                log.warning('YAM %s_gripper measured normalized value=%.6f outside [0, 1]; '
                            'clipped to %.6f. Check calibrated gripper limits if persistent.',
                            side, value[6], clipped)
            value[6] = clipped
            positions.append(value)
        joints = np.r_[positions[0][:6], positions[1][:6]]
        details = _joint_bounds_details(joints, self.low, self.high)
        if details:
            log.warning('YAM measured joint position outside configured bounds: %s', details)
        return positions

    def roboeval_observation_timing(self):
        return {name: camera.observation_timing() for name, camera in self.cameras.items()
                if callable(getattr(camera, 'observation_timing', None))}

    def roboeval_limits(self):
        from i2rt.motor_drivers.utils import MotorType
        def sdk_limits(arm):
            clip = getattr(arm, '_clip_motor_torque', None)
            bounds = getattr(arm, '_joint_limits', None)
            return dict(
                joint_bounds_rad=None if bounds is None else np.asarray(bounds).tolist(),
                feedforward_torque_clip_abs_nm=float(clip) if clip is not None and np.isfinite(clip) else None,
                feedforward_torque_clip_status=('unavailable' if clip is None else
                    'finite' if np.isfinite(clip) else 'unbounded'),
                torque_clip_semantics='SDK clips feedforward/gravity torque only; onboard PD can produce larger measured torque',
                independent_measured_speed_limit_rad_s=None,
                independent_total_torque_limit_nm=None,
                operating_limit_status='not supplied by this adapter; do not substitute URDF placeholders or protocol bounds')
        return {side: dict(joint_low_rad=self.low[6*i:6*(i+1)].tolist(),
                          joint_high_rad=self.high[6*i:6*(i+1)].tolist(),
                          joint_max_step_rad=self.max_step[6*i:6*(i+1)].tolist(),
                          gripper_motor_limits_rad=np.asarray(arm._gripper_limits).tolist(),
                          joint_step_mode=self.joint_step_mode, joint_limit_mode=self.joint_limit_mode,
                          joint_limit_margin_rad=self.joint_limit_margin,
                          nominal_control_hz=30,
                          gripper_force_limit_n=getattr(arm, '_limit_gripper_force', None),
                          gripper_force_limit_source='SDK arm._limit_gripper_force; negative means disabled',
                          runtime_limits_source='active YAM adapter and SDK arm attributes',
                          independent_firmware_limits_status='not_read',
                          sdk_limits=sdk_limits(arm),
                          step_limit_semantics='command displacement bound, not a measured joint-speed limit',
                          protocol_limit_semantics='encoding clamp and feedback scaling range; not independently measured operating limits',
                          motor_protocol_envelopes=[dict(motor_id=motor_id, motor_type=motor_type,
                              torque_min_nm=MotorType.get_motor_constants(motor_type).TORQUE_MIN,
                              torque_max_nm=MotorType.get_motor_constants(motor_type).TORQUE_MAX,
                              velocity_min_rad_s=MotorType.get_motor_constants(motor_type).VELOCITY_MIN,
                              velocity_max_rad_s=MotorType.get_motor_constants(motor_type).VELOCITY_MAX)
                              for motor_id, motor_type in arm.motor_chain.motor_list[:6]])
                for i, (side, arm) in enumerate(zip(self.roboeval_arm_ids, self.arms))}

    def start_roboeval(self, recorder):
        from ..roboeval_camera import ContinuousCamera
        if self._roboeval is not None:
            raise RuntimeError('YAM RoboEval already active')
        # Check SDK support before attaching producers, without changing control.
        self.get_roboeval_feedback()
        self._roboeval = recorder
        for name in tuple(self.cameras):
            camera_key = name.removesuffix('_image') if name != 'head_image' else name
            self.cameras[name] = ContinuousCamera(self.cameras[name], camera_key, recorder)

    def stop_roboeval(self):
        self._roboeval = None
        for camera in self.cameras.values():
            if callable(getattr(camera, 'detach', None)):
                camera.detach()





    def get_observation(self):
        if self.closed:
            raise RuntimeError('YAM is closed')
        images = {name: camera.read() for name, camera in self.cameras.items()}
        extra = {}
        if self.depth_role is not None:
            # Aligned to the color image just read; sent only to the Policy Server.
            depth, intrinsics = self.cameras[self.depth_role].read_depth()
            extra = {f'{self.depth_role}_depth_m': depth,
                     f'{self.depth_role}_intrinsics': intrinsics}
        left, right = self._read_positions()
        return RobotObservation(images, np.r_[left[:6], right[:6]].astype(np.float32),
                                np.array([left[6], right[6]], dtype=np.float32),
                                np.empty(0, dtype=np.float32), extra)  # FK is unavailable, not zero.

    def _validated_action(self, action, *, policy=False):
        value = _vector(action, 14, 'YAM action')
        joints = np.r_[value[:6], value[7:13]]
        if policy and self.joint_limit_mode == 'clip':
            low, high = self.low + self.joint_limit_margin, self.high - self.joint_limit_margin
            details = _joint_bounds_details(joints, low, high)
            grippers = [f'{side}_gripper: target={value[i]:.6f}'
                        for side, i in (('left', 6), ('right', 13)) if not 0 <= value[i] <= 1]
            if details or grippers:
                log.warning('YAM policy targets clipped to limits: %s', '; '.join(filter(None, [details, *grippers])))
                joints = np.clip(joints, low, high)
                value = value.copy()
                value[:6], value[7:13] = joints[:6], joints[6:]
                value[[6, 13]] = np.clip(value[[6, 13]], 0, 1)
        if np.any(joints < self.low) or np.any(joints > self.high):
            _bounds_error('YAM action exceeds joint limits: ' + _joint_bounds_details(joints, self.low, self.high))
        if np.any(value[[6, 13]] < 0) or np.any(value[[6, 13]] > 1):
            details = '; '.join(f'{side}_gripper: target={value[i]:.6f}, low=0.000000, high=1.000000'
                                for side, i in (('left', 6), ('right', 13)) if not 0 <= value[i] <= 1)
            _bounds_error('YAM grippers must be in [0, 1] (0 closed, 1 open): ' + details)
        return value

    def _interpolation(self, action):
        """MolmoAct-style linear targets, with a strict command spacing bound.

        Read actual feedback once at the start, then interpolate commands. This
        bounds command increments, not tracking error or physical joint speed.
        """
        target = self._validated_action(action, policy=True)
        left, right = self._read_positions()
        start = self._validated_action(np.r_[left, right])
        limits = np.r_[self.max_step[:6], .01, self.max_step[6:], .01]
        intervals = max(1, int(np.ceil(np.max(np.abs(target - start) / limits))))
        if intervals > 100:
            raise ValueError(f'YAM interpolation requires {intervals} intervals (maximum 100); '
                             'check starting pose and target')
        # ceil + intervals+1 avoids upstream floor/linspace endpoint overshoot.
        return np.linspace(start, target, intervals + 1)[1:]

    def execute(self, action):
        if self.joint_step_mode != 'interpolate':
            return self._execute_single(action)
        for target in self._interpolation(action):
            started = time.monotonic()
            self._send_action(target)
            time.sleep(max(0, 1 / 30 - (time.monotonic() - started)))

    async def execute_async(self, action, robot_call):
        """Keep each SDK call on its owning thread; allow cancellation per tick."""
        if self.joint_step_mode != 'interpolate':
            return await robot_call(self._execute_single, action)
        targets = await robot_call(self._interpolation, action)
        for target in targets:
            started = time.monotonic()
            await robot_call(self._send_action, target)
            await asyncio.sleep(max(0, 1 / 30 - (time.monotonic() - started)))

    def _execute_single(self, action):
        if self.joint_step_mode == 'clip_commanded':
            return self._execute_clip_commanded(action)
        value = self._validated_action(action, policy=True)
        joints = np.r_[value[:6], value[7:13]]
        left, right = self._read_positions()
        measured = np.r_[left[:6], right[:6]]
        if self.joint_step_mode == 'clip' and (np.any(measured < self.low) or np.any(measured > self.high)):
            _bounds_error('YAM measured position exceeds joint limits; cannot clip action: ' +
                          _joint_bounds_details(measured, self.low, self.high))
        delta = joints - measured
        exceeded = np.flatnonzero(np.abs(delta) > self.max_step)
        if exceeded.size:
            details = '; '.join(
                f'{"left" if i < 6 else "right"}_joint{i % 6 + 1}: '
                f'measured={measured[i]:.6f}, target={joints[i]:.6f}, '
                f'delta={delta[i]:.6f}, limit={self.max_step[i]:.6f}'
                for i in exceeded)
            if self.joint_step_mode != 'clip':
                _bounds_error('YAM action exceeds joint_max_step from measured position: ' + details)
            # Bound each target against fresh feedback, never the previous command.
            # Keep absolute limits strict; do not attempt recovery from outside them.
            limited = measured + np.clip(delta, -self.max_step, self.max_step)
            value[:6], value[7:13] = limited[:6], limited[6:]
            log.warning('YAM joint targets clipped (radians): %s', details)
        self._send_action(value)

    def _execute_clip_commanded(self, action):
        """Clamp against the previously commanded target, as LeRobot's
        eval_yam_joint_policy does; the first command is bounded by measured
        feedback. Joints use joint_max_step, grippers gripper_max_step."""
        value = self._validated_action(action, policy=True)
        if self._last_command is None:
            left, right = self._read_positions()
            self._last_command = self._validated_action(np.r_[left, right])
        previous = self._last_command
        limits = np.r_[self.max_step[:6], self.gripper_max_step, self.max_step[6:], self.gripper_max_step]
        delta = value - previous
        exceeded = np.flatnonzero(np.abs(delta) > limits)
        if exceeded.size:
            names = [f'left_joint{i + 1}' for i in range(6)] + ['left_gripper']
            names += [f'right_joint{i + 1}' for i in range(6)] + ['right_gripper']
            log.warning('YAM targets clipped against previous command: %s', '; '.join(
                f'{names[i]}: previous={previous[i]:.6f}, target={value[i]:.6f}, '
                f'delta={delta[i]:.6f}, limit={limits[i]:.6f}' for i in exceeded))
            value = previous + np.clip(delta, -limits, limits)
        self._send_action(value)
        self._last_command = value

    def enable_linear_monitor(self):
        if getattr(self, '_linear_monitor', None) is None:
            from ..yam_motion import YAMMotionMonitor, configure_deployment_gains
            monitor = YAMMotionMonitor(self)
            monitor.snapshot()  # Verify SDK support before allowing un-clipped control.
            configure_deployment_gains(self.arms)
            self._linear_monitor = monitor
            monitor.thread.start()

    def _send_action(self, action):
        monitor = getattr(self, '_linear_monitor', None)
        if monitor is None:
            return self._send_action_unlocked(action)
        with monitor.lock:
            if monitor.fault is not None:
                raise RuntimeError(f'Latched YAM motion fault: {monitor.fault}')
            result = self._send_action_unlocked(action)
            monitor.command = np.asarray(action).copy()
            return result

    def _send_action_unlocked(self, action):
        if self.closed:
            raise RuntimeError('YAM is closed')
        value = self._validated_action(action)
        try:
            # Both commands validated before either arm moves. CAN writes are sequential.
            self.arms[0].command_joint_pos(value[:7].copy())
            if self._roboeval is not None:
                self._roboeval.sent("left", value[:7])
            self.arms[1].command_joint_pos(value[7:].copy())
            if self._roboeval is not None:
                self._roboeval.sent("right", value[7:])
        except BaseException:
            monitor = getattr(self, '_linear_monitor', None)
            if monitor is not None:
                monitor.trip('YAM command publication failed')
                raise
            try:
                self.close()
            except Exception:
                log.exception('YAM command failure cleanup failed')
            raise

    def _startup_feedback(self, left, right):
        """Clamp only small measured boundary offsets, never policy targets."""
        value = _vector(np.r_[left, right], 14, 'YAM startup feedback').copy()
        indices = np.r_[0:6, 7:13]
        joints = value[indices]
        bounded = np.clip(joints, self.low, self.high)
        # Up to 0.005 rad (0.29 degrees) of encoder/settling offset at a limit.
        # Commands remain inside the original bounds; larger excursions fail.
        if np.any(np.abs(joints - bounded) > .005):
            return self._validated_action(value)
        if np.any(joints != bounded):
            log.warning('YAM startup: clamping small measured boundary offset: %s',
                        _joint_bounds_details(joints, self.low, self.high))
        value[indices] = bounded
        return self._validated_action(value)

    async def move_to_startup(self, robot_call, interrupted):
        """Ramp to the startup pose with open grippers before first observation/inference."""
        goal = self.startup_joint_position
        if goal is None:
            return
        if getattr(self, 'playback_mode', 'legacy') == 'linear':
            return await self._move_to_startup_linear(robot_call, interrupted)
        left, right = await robot_call(self._read_positions)
        feedback = self._startup_feedback(left, right)
        start = np.r_[feedback[:6], feedback[7:13]]
        grippers = feedback[[6, 13]]
        # One common interpolation fraction preserves the joint-space line.
        increment = np.minimum(self.max_step, .15 / 30)
        steps = max(1, int(np.ceil(np.max(np.abs(goal - start) / increment))),
                    int(np.ceil(np.max(1 - grippers) / min(self.gripper_max_step, 1 / 30))))
        print('YAM startup: moving to configured pose before inference.', flush=True)
        deadline = time.monotonic() + steps / 30 + 10
        tick = 0
        settled = 0
        while time.monotonic() < deadline:
            if interrupted():
                raise RuntimeError('YAM startup interrupted before inference')
            tick += 1
            fraction = min(tick / steps, 1.0)
            target = start + fraction * (goal - start)
            opening = grippers + fraction * (1 - grippers)
            action = np.r_[target[:6], opening[0], target[6:], opening[1]]
            await robot_call(self._send_action, action)
            self._last_command = action.copy()
            await asyncio.sleep(1 / 30)
            left, right = await robot_call(self._read_positions)
            measured = np.r_[left[:6], right[:6]]
            settled = settled + 1 if tick >= steps and np.all(
                np.abs(measured - goal) <= self.zero_position_tolerance) and min(left[6], right[6]) >= .95 else 0
            if settled >= 3:
                print('YAM startup pose reached; ready for first observation.', flush=True)
                return
        raise RuntimeError('YAM startup pose not reached; inference has not started')

    async def _move_to_startup_linear(self, robot_call, interrupted):
        """Use the same bounded bootstrap as the vendored playback controller."""
        from ..playback.fixed_target_playback import FixedTargetPlayback
        self.enable_linear_monitor()
        left, right = await robot_call(self._read_positions)
        start = self._startup_feedback(left, right)
        goal = self.startup_joint_position
        target = self._validated_action(np.r_[goal[:6], 1., goal[6:], 1.])
        indices = np.r_[0:6, 7:13]
        if (np.all(np.abs(start[indices] - target[indices]) <= self.zero_position_tolerance)
                and min(start[6], start[13]) >= .95):
            return  # Already there: no artificial ramp or settling delay.
        begin = time.monotonic()
        motion = FixedTargetPlayback(start, target, 1 / 200, 1., begin)
        print(f'YAM startup: bounded command ramp {motion.duration * 1000:.0f} ms; '
              'then checking measured arrival.', flush=True)
        settled = 0
        tick = begin
        while time.monotonic() < begin + motion.duration + 10:
            if interrupted():
                raise RuntimeError('YAM startup interrupted before inference')
            action, finished = motion.sample(time.monotonic())
            await robot_call(self._send_action, action)
            self._last_command = action.copy()
            left, right = await robot_call(self._read_positions)
            measured = np.r_[left[:6], right[:6]]
            settled = settled + 1 if finished and np.all(
                np.abs(measured - goal) <= self.zero_position_tolerance
            ) and min(left[6], right[6]) >= .95 else 0
            if settled >= 3:
                return
            tick = max(tick + 1 / 200, time.monotonic())
            await asyncio.sleep(max(0, tick - time.monotonic()))
        raise RuntimeError('YAM startup pose not reached; inference has not started')

    async def finish_trial(self, robot_call):
        """Return to zero; caller must gate execution and cancellation.

        Zero refers to calibrated joint angles, not a collision-checked park pose.
        Keep grippers unchanged. Await each short SDK operation on the robot's
        existing executor so cancellation cannot leave a homing thread running.
        """
        print('YAM return: moving arm joints to zero; grippers unchanged.', flush=True)
        left, right = await robot_call(self._read_positions)
        start = np.r_[left[:6], right[:6]]
        # Sag/overshoot can leave a joint marginally past its limit; homing moves it back
        # inside, so start the ramp from the clamped pose. Larger excursions still fail.
        clamped = np.clip(start, self.low, self.high)
        if np.any(np.abs(start - clamped) > .05):
            self._validated_action(np.r_[left, right])
        if np.any(start != clamped):
            log.warning('YAM return: start pose slightly outside joint limits, clamped: %s',
                        _joint_bounds_details(start, self.low, self.high))
        target = clamped
        measured = target.copy()
        grippers = np.array([left[6], right[6]])
        # Fixed command ramp, independent of feedback lag (as in interpolation).
        # This limits commanded motion, not physical velocity or tracking error.
        increment = np.minimum(self.max_step, .15 / 30)
        deadline = time.monotonic() + 60
        settled = 0
        zero_sent = False
        while time.monotonic() < deadline:
            target = target - np.clip(target, -increment, increment)
            action = np.r_[target[:6], grippers[:1], target[6:], grippers[1:]]
            await robot_call(self._send_action, action)
            if not zero_sent and np.all(target == 0):
                zero_sent = True
                print('YAM zero target sent; waiting for measured position confirmation.', flush=True)
            await asyncio.sleep(1 / 30)
            left, right = await robot_call(self._read_positions)
            measured = np.r_[left[:6], right[:6]]
            settled = settled + 1 if np.all(target == 0) and np.all(np.abs(measured) <= self.zero_position_tolerance) else 0
            if settled >= 3:
                if self.open_grippers_after_home:
                    print('YAM home reached; opening both grippers.', flush=True)
                    opening = np.array([left[6], right[6]])
                    open_deadline = time.monotonic() + 5
                    open_settled = 0
                    while time.monotonic() < open_deadline:
                        opening = np.minimum(1.0, opening + min(self.gripper_max_step, 1 / 30))
                        await robot_call(self._send_action, np.r_[np.zeros(6), opening[0],
                                                                  np.zeros(6), opening[1]])
                        await asyncio.sleep(1 / 30)
                        left, right = await robot_call(self._read_positions)
                        open_settled = open_settled + 1 if (np.all(opening == 1) and
                            min(left[6], right[6]) >= .95) else 0
                        if open_settled >= 3:
                            break
                    else:
                        raise RuntimeError('YAM grippers did not confirm open after homing')
                print('YAM zero position reached; proceeding to torque shutdown.', flush=True)
                return
        details = '; '.join(
            f'{"left" if i < 6 else "right"}_joint{i % 6 + 1}: '
            f'measured={measured[i]:.6f}, target={target[i]:.6f}'
            for i in range(12))
        raise RuntimeError('YAM move to zero timed out; position was not confirmed; '
                           f'zero_target_sent={zero_sent}, tolerance={self.zero_position_tolerance:.6f} rad; {details}')

    @staticmethod
    def _zero_recovery_choice():
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if line == '':
                return None
            choice = line.strip().lower()
            if choice == '':
                return 'retry'
            if choice in ('s', 'skip'):
                return 'skip'
            print('Press Enter to retry, or type s then Enter to skip and release torque.', flush=True)
        return None

    async def hold_for_recovery(self, robot_call):
        """Keep SDK position control alive after a failed return, until retried.

        No automatic torque release on a healthy connection. The evaluation
        caller handles first cancellation; forced exit cannot guarantee hold.
        """
        monitor = getattr(self, '_linear_monitor', None)
        if monitor is not None and monitor.fault is not None:
            print(f'YAM motion fault: {monitor.fault}. Gravity+damping remains active. '
                  'Support the arms, then type s and Enter to shut down. Restart required.', flush=True)
            while self._zero_recovery_choice() != 'skip':
                await asyncio.sleep(.1)
            return
        while True:
            left, right = await robot_call(self._read_positions)
            await robot_call(self._send_action, np.r_[left, right])
            print('YAM return failed: position hold commanded; automatic torque shutdown paused. '
                  'Keep this process running. Press Enter to retry return to zero, '
                  'or type s then Enter to SKIP and RELEASE TORQUE (support the arms first). '
                  'Repeated Ctrl+C may force shutdown and release torque.', flush=True)
            choice = self._zero_recovery_choice()
            while choice is None:
                await asyncio.sleep(.1)
                choice = self._zero_recovery_choice()
            if choice == 'skip':
                print('YAM return skipped by operator; zero position NOT confirmed. '
                      'Proceeding to torque shutdown.', flush=True)
                return
            try:
                await self.finish_trial(robot_call)
                return
            except Exception as exc:
                if self.closed:
                    raise
                print(f'YAM return retry failed: {exc}', flush=True)

    def close(self):
        if self.closed:
            return
        monitor = getattr(self, '_linear_monitor', None)
        if monitor is not None:
            monitor.close()
        self.closed = True
        errors = []
        self._telemetry_stop.set()
        if self._telemetry_thread is not None:
            self._telemetry_thread.join(timeout=_CONTROL_JOIN_TIMEOUT)
            if self._telemetry_thread.is_alive():
                errors.append(RuntimeError('YAM gripper telemetry thread did not stop'))
        for resource in [*self.arms, *self.cameras.values()]:
            try:
                if any(resource is arm for arm in self.arms):
                    _close_arm(resource)
                else:
                    resource.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError('YAM resource shutdown failed') from errors[0]
