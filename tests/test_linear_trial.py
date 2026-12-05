import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from colosseum_client.linear_trial import PlaybackWorker, run_linear_trial
from colosseum_client.playback.linear_chunk_playback import LinearChunkPlayback


def playback():
    p = LinearChunkPlayback(1/30, np.tile([-10., 10.], (14, 1)), np.zeros(14), 0)
    p.enqueue(1, np.array([np.full(14, i*.01) for i in range(5)]), 0)
    p.sample(0)
    p.sample(1)
    return p


def test_late_chunk_continuous_and_missing_deadline_holds():
    p = playback()
    t = p.segment[2]
    before = p.sample(t + 4.5/30)
    p.enqueue(2, np.array([np.full(14, .08+i*.01) for i in range(5)]), t+4.5/30)
    np.testing.assert_allclose(p.sample(t+4.5/30), before)
    np.testing.assert_allclose(p.sample(t+4.75/30), .0625)
    np.testing.assert_allclose(p.sample(t+5/30+1e-10), .08)
    p = playback()
    t = p.segment[2]
    end = p.sample(t+5/30)
    np.testing.assert_allclose(p.sample(t+2), end)


class Robot:
    action_space_name = 'joint_position'
    action_dim = 14
    joint_step_mode = 'clip'
    low = np.full(12, -10.)
    high = np.full(12, 10.)
    def __init__(self):
        self.sent = []
    def _read_positions(self):
        return np.zeros(7), np.zeros(7)
    def _validated_action(self, row, **kwargs):
        return np.asarray(row)
    def enable_linear_monitor(self):
        pass
    def _send_action(self, target):
        self.sent.append((time.monotonic(), target.copy()))


def test_worker_stop_freezes_and_copies_chunks():
    r = Robot()
    stop = threading.Event()
    w = PlaybackWorker(r, stop.is_set)
    data = np.zeros((5,14))
    w.enqueue(1, data)
    data[:] = 1
    w.thread.start()
    time.sleep(.04)
    stop.set()
    w.close()
    count = len(r.sent)
    time.sleep(.02)
    assert len(r.sent) == count and count >= 2
    assert not any(target.any() for _, target in r.sent)


async def run_test(monkeypatch, infer, r, stopped):
    import colosseum_client.linear_trial as mod
    monkeypatch.setattr(mod, 'protobuf_observation', lambda obs, **kw: kw['control_step'])
    monkeypatch.setattr(mod, 'action_chunk', lambda plan, **kw: np.zeros((5,14)))
    async def robot_call(fn, *args):
        return await asyncio.to_thread(fn, *args)
    return await run_linear_trial(robot=r, client=SimpleNamespace(model={'control_hz':30}, infer=infer),
        config=SimpleNamespace(control_hz=30,image_encoding='raw',jpeg_quality=90,deadline_ms=1000),
        task={'instruction':'test','max_steps':10},robot_call=robot_call,
        read_observation=lambda *args: None,stopped=stopped,recorder=None,roboeval=None,
        event=lambda *a, **kw:None,local_mode=False,deadline=None)


@pytest.mark.asyncio
async def test_inference_overlaps_playback_and_cleanup(monkeypatch):
    r = Robot()
    calls = []
    async def infer(obs, **kw):
        calls.append((obs, len(r.sent)))
        await asyncio.sleep(.04)
        return SimpleNamespace(plan_id=len(calls), done=len(calls)==2)
    steps = await run_test(monkeypatch, infer, r, lambda:False)
    assert steps == 5  # Terminal zeros are not an executable second chunk.
    assert [c[0] for c in calls] == [0,5]
    assert calls[1][1] > calls[0][1]
    assert len(r.sent) > 25
    count = len(r.sent)
    await asyncio.sleep(.02)
    assert len(r.sent) == count


@pytest.mark.asyncio
async def test_stop_during_inference_cancels_request(monkeypatch):
    r = Robot()
    stop = threading.Event()
    cancelled = asyncio.Event()
    async def infer(*args, **kw):
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()
    asyncio.get_running_loop().call_later(.04, stop.set)
    await run_test(monkeypatch, infer, r, stop.is_set)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_inference_error_stops_command_worker(monkeypatch):
    r = Robot()
    async def infer(*args, **kw):
        await asyncio.sleep(.02)
        raise RuntimeError('transport failed')
    with pytest.raises(RuntimeError, match='transport failed'):
        await run_test(monkeypatch, infer, r, lambda:False)
    count = len(r.sent)
    await asyncio.sleep(.02)
    assert len(r.sent) == count


def test_worker_failure_is_reported():
    r = Robot()
    def fail(target):
        raise ValueError('motor failed')
    r._send_action = fail
    w = PlaybackWorker(r, lambda:False)
    w.thread.start()
    w.quit.wait(1)
    with pytest.raises(ValueError, match='motor failed'):
        w.close()
    assert not w.thread.is_alive()


def test_measured_monitor_matches_deployment_thresholds():
    from colosseum_client.playback.measured_motion import MeasuredMotionMonitor
    m = MeasuredMotionMonitor()
    q = np.zeros(14)
    # A 0.5 rad gap is allowed (legacy clip limited this to .35).
    assert m.evaluate(q,q,q,np.ones(14),np.full(14,.5),now=0,wall_time=1) is None
    v = q.copy()
    v[0] = 6.1
    assert m.evaluate(q,v,q,np.ones(14),q,now=.001,wall_time=1) is None
    fault = m.evaluate(q,v,q,np.ones(14),q,now=.022,wall_time=1)
    assert fault.code == 'measured_overspeed'
    assert m.evaluate(q,q,q,np.ones(14),q,now=.1,wall_time=1) == fault


def test_motion_fault_damps_both_arms():
    from colosseum_client.yam_motion import YAMMotionMonitor
    sent = []
    arm = SimpleNamespace(_kd=np.ones(7), command_joint_state=sent.append)
    m = YAMMotionMonitor(SimpleNamespace(arms=[arm,arm]))
    m.trip('test fault')
    assert len(sent) == 2
    assert not sent[0]['kp'].any() and sent[0]['kd'].all()
    assert m.fault == 'test fault'


@pytest.mark.asyncio
async def test_startup_already_at_target_does_not_wait():
    from colosseum_client.robots.yam import YAMRobot
    r = YAMRobot.__new__(YAMRobot)
    r.startup_joint_position = np.zeros(12)
    r.zero_position_tolerance = .05
    r.enable_linear_monitor = lambda:None
    r._read_positions = lambda:(np.r_[np.zeros(6),1.],np.r_[np.zeros(6),1.])
    r._validated_action = lambda x:x
    async def call(fn, *args):
        return fn(*args)
    await asyncio.wait_for(r._move_to_startup_linear(call, lambda:False), .1)


def test_deployment_gains_and_force_profile():
    from colosseum_client.yam_motion import configure_deployment_gains
    class Limiter:
        def __init__(self, **kw):
            self.options = kw
    gains = []
    arm = SimpleNamespace(_state_lock=threading.Lock(), _gripper_force_limiter=Limiter(),
        _gripper_type='linear', _arm_type='yam', _gripper_index=6,
        update_kp_kd=lambda kp,kd:gains.append((kp,kd)))
    configure_deployment_gains([arm])
    np.testing.assert_array_equal(gains[0][0], [80,80,80,10,10,10,10])
    np.testing.assert_array_equal(gains[0][1], [5,5,5,1.5,1.5,1.5,.5])
    assert arm._limit_gripper_force == 20
    assert arm._gripper_force_limiter.options['average_torque_window'] == .02


def test_feedback_stale_and_gross_separation():
    from colosseum_client.playback.measured_motion import MeasuredMotionMonitor
    z = np.zeros(14)
    m = MeasuredMotionMonitor()
    assert m.evaluate(z,z,z,np.ones(14),z,now=0,wall_time=1.2).code == 'stale_feedback'
    m = MeasuredMotionMonitor()
    target = np.full(14,1.1)
    assert m.evaluate(z,z,z,np.ones(14),target,now=0,wall_time=1) is None
    assert m.evaluate(z,z,z,np.ones(14),target,now=.051,wall_time=1).code == 'leader_follower_separation'


def test_control_trace_records_arrays_and_completion(tmp_path):
    import json
    from colosseum_client.control_trace import ControlTrace
    path = tmp_path/'control-trace.jsonl'
    t = ControlTrace(path)
    t.emit('command', target=np.zeros(14), feedback={'velocity':np.ones(14)})
    t.close()
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows[0]['feedback']['velocity'] == [1]*14
    assert rows[-1] == {'kind':'trace_end','dropped':0}
