"""Interactive Open/Fine-tuning evaluation with durable upload/result recovery."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import asyncio
import base64
import hashlib
import json
import os
from urllib.parse import quote
from pathlib import Path
import select
import sys
import ssl
import time
from urllib.parse import urlsplit, urlunsplit

import threading

import httpx
import numpy as np

from . import colosseum_pb2 as pb
from .adapters import make_robot
from .diagnostics import read_observation, execute_robot_action_async, close_resources, ACTION_EXECUTION_SKIPPED
from .client import ColosseumClient, ProtocolError
from .recording import TrialRecorder, OptionalRecording
from .task_annotations import difficulty, exported_difficulties, set_difficulty
from .http_diagnostics import log_http_error
from .navigation import ROVER_TYPE
from .robot_runner import action_chunk, protobuf_observation


def api_url(config):
    parts = urlsplit(config.url)
    return config.api_url or urlunsplit(('https' if parts.scheme == 'wss' else 'http', parts.netloc, '', '', ''))


class NoAssignment(RuntimeError):
    pass


def sha256_stream(source):
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b''):
        digest.update(block)
    return digest.digest()


def trial_cameras(config, task):
    """Use Router-required cameras plus explicit local recording cameras."""
    names = []
    for name in list(task.get('cameras') or []) + list(config.cameras):
        if name not in names:
            names.append(name)
    return names


class EvalAPI:
    def __init__(self, config):
        self.config = config
        self.log_dir = Path(config.evaluation_dir)
        self.client = httpx.Client(base_url=api_url(config).rstrip('/'),
            headers={'Authorization': f'Bearer {config.token}', 'X-Colosseum-Institution': quote(config.institution.strip(),safe='')}, timeout=30, trust_env=False, verify=ssl.create_default_context())

    def request(self, method, path, body=None):
        if method.upper() == 'POST' and path == '/next' and getattr(self.config, 'llm_api_urls', []):
            body = {**body, 'llm_api_urls': self.config.llm_api_urls,
                    'llm_providers': self.config.llm_providers}
        response = self.client.request(method, '/api/eval' + path, json=body,
            timeout=1800 if path.endswith('/dataset/complete') else 30)
        if response.status_code == 409:
            detail = response.json().get('detail', '')
            if detail.startswith(('No trial available', 'No pair available')):
                raise NoAssignment(detail)
        if response.is_error:
            reason = log_http_error(response, operation='Evaluation API', log_dir=self.log_dir)
            raise RuntimeError(f'Evaluation API {response.status_code}: {reason}')
        return response.json()

    def upload(self, run_id, camera, path):
        with path.open('rb') as source:
            checksum = base64.b64encode(sha256_stream(source)).decode()
        route = f'/runs/{run_id}/videos/{camera}'
        target = self.request('POST', route + '/upload-url',
                              {'size': path.stat().st_size, 'checksum_sha256': checksum})
        if target.get('complete'):
            return
        if target['storage'] == 'local':
            with path.open('rb') as source:
                response = self.client.put('/api/eval' + route, content=source,
                    headers={'Content-Type': 'video/mp4'}, timeout=300)
            if response.is_error:
                log_http_error(response, operation='Local video upload', log_dir=getattr(self, 'log_dir', None))
                raise RuntimeError(f'Local video upload failed ({response.status_code}); resume to retry')
        elif target['storage'] == 's3':
            # Separate HTTP client: never forward the Colosseum bearer token to S3.
            with httpx.Client(timeout=300, trust_env=False) as upload_client, path.open('rb') as source:
                response = upload_client.put(target['url'], content=source, headers=target['headers'])
            if response.status_code not in {200, 201, 204, 412}:
                log_http_error(response, operation='S3 video upload', log_dir=getattr(self, 'log_dir', None))
                raise RuntimeError(f'S3 upload failed ({response.status_code}); resume to retry')
            # 412 may mean a prior upload succeeded but its response was lost.
            self.request('POST', route + '/complete')
        else:
            raise RuntimeError('Unknown video storage mode')

    from .dataset_guard import locked_upload

    @locked_upload
    def upload_dataset(self, run_id, root):
        root = Path(root)
        from .roboeval_export import validate_uploaded_extension
        validate_uploaded_extension(root)
        files = []
        for path in sorted(root.rglob('*')):
            if path.is_file():
                with path.open('rb') as source:
                    checksum = base64.b64encode(sha256_stream(source)).decode()
                files.append({'path': path.relative_to(root).as_posix(),
                              'size': path.stat().st_size, 'checksum_sha256': checksum})
        route = f'/runs/{run_id}/dataset'
        if getattr(getattr(self, 'config', None), 'dataset_url', ''):
            from .hub_upload import upload_episode
            source = upload_episode(self.config, run_id, root, files, self.request)
            self.request('POST', route, {'files': files, 'source': source})
            self.request('POST', route + '/complete')
            return
        self.request('POST', route, {'files': files})
        for index, file in enumerate(files, 1):
            query = '?path=' + quote(file['path'], safe='')
            target = self.request('POST', route + '/upload-url' + query)
            if target.get('complete'):
                continue
            path = root / file['path']
            print(f"Uploading dataset {index}/{len(files)}: {file['path']}", flush=True)
            if target['storage'] == 's3':
                with httpx.Client(timeout=600, trust_env=False) as upload_client, path.open('rb') as source:
                    try:
                        response = upload_client.put(target['url'], content=source, headers=target['headers'])
                    except httpx.HTTPError:
                        raise RuntimeError('Dataset S3 connection failed; resume to retry') from None
                if response.status_code not in {200, 201, 204, 412}:
                    log_http_error(response, operation='Dataset S3 upload', log_dir=getattr(self, 'log_dir', None))
                    raise RuntimeError(f'Dataset S3 upload failed ({response.status_code}); resume to retry')
            elif target['storage'] == 'local':
                with path.open('rb') as source:
                    response = self.client.put('/api/eval' + route + '/file' + query, content=source,
                                               headers={'Content-Type': 'application/octet-stream'}, timeout=600)
                if response.is_error:
                    log_http_error(response, operation='Dataset local upload', log_dir=getattr(self, 'log_dir', None))
                    raise RuntimeError(f'Dataset local upload failed ({response.status_code}); resume to retry')
            else:
                raise RuntimeError('Unknown dataset storage mode')
        self.request('POST', route + '/complete')

    def close(self):
        self.client.close()


def ask(prompt, options=None):
    """Operator prompt. The terminal reads stdin; the local operator page (rover_ui) replaces this
    to show the same question as a form. ``options`` lists the valid answers as values or (value, label)."""
    return input(prompt)


class SessionStopped(RuntimeError):
    """The operator ended the session while a question was pending."""


# Set by the operator page: INTERRUPT ends the running trial, STOP ends the session before the next one.
INTERRUPT = threading.Event()
STOP = threading.Event()


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w') as output:
        json.dump(document, output, indent=2)
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def progress(label):
    while True:
        raw = ask(f'{label} partial success (0–100): ').strip()
        try:
            value = float(raw)
            if 0 <= value <= 100:
                return value / 100
        except ValueError:
            pass
        print('Enter a number from 0 to 100.')


def yes_no(label):
    while True:
        choice = ask(label + ' (y/n): ', options=[('y', 'Yes'), ('n', 'No')]).strip().lower()
        if choice in {'y', 'yes', 'n', 'no'}:
            return choice in {'y', 'yes'}


def rover_score(label):
    """Earth Rover outcome on the V4 0-4 rubric, mapped onto success/partial_success."""
    print('Navigation rubric: 0 no progress, 1 left the start area toward the goal, 2 substantial progress, '
          '3 reached the destination without completing, 4 full success (declared done, stopped for the hold '
          'time, arrived; no collision, boundary violation or human help).')
    while True:
        raw = ask(f'{label} navigation score (0-4): ', options=[(str(score), str(score)) for score in range(5)]).strip()
        if raw.isdecimal() and 0 <= int(raw) <= 4:
            score = int(raw)
            return {'success': score == 4, 'partial_success': score / 4}
        print('Enter a whole number from 0 to 4.')


def rover_bot(config):
    """The rover to connect: adapter_config.bot_slug, --bot, or a prompt, like the SDK's BOT_SLUG."""
    settings = config.adapter_config
    if config.test or settings.get('link', 'frodobots') != 'frodobots' or settings.get('bot_slug'):
        return config
    while True:
        slug = ask('Bot slug: ').strip()
        if slug:
            from dataclasses import replace
            return replace(config, adapter_config={**settings, 'bot_slug': slug})
        print('Enter the slug of the Earth Rover to connect.')


def rover_session(config):
    """A FrodoBots backend session for mission lookup, or None when the trial does not ride a real rover."""
    settings = config.adapter_config
    if config.test or settings.get('link', 'frodobots') != 'frodobots':
        return None
    from .robots.earth_rover.session import DEFAULT_API_URL, FrodobotsSession
    from .robots.earth_rover_mini_plus import resolve_secret
    return FrodobotsSession(resolve_secret(settings.get('sdk_token')), settings.get('bot_slug'),
                            api_url=settings.get('frodobots_api_url', DEFAULT_API_URL))


def select_rover_mission(config, session):
    """The bot's mission, like the SDK's start-mission: a configured slug, or a prompt over the bot's SDK-enabled missions."""
    missions = session.missions()
    wanted = config.adapter_config.get('mission_slug')
    if wanted:
        mission = next((mission for mission in missions if mission.get('slug') == wanted), None)
        if mission is None:
            raise ValueError(f'{wanted} is not an SDK-enabled active mission of {session.bot_slug}')
        return mission
    if not missions:
        raise NoAssignment(f'{session.bot_slug} has no SDK-enabled active missions; create one in the FrodoBots admin')
    print(f'\nMissions on {session.bot_slug}:')
    labels = [f"{mission.get('slug')}  [{mission.get('type')}, {mission.get('checkpoints_count') or 0} checkpoints]  {mission.get('name', '')}"
              for mission in missions]
    for index, label in enumerate(labels, 1):
        print(f'{index}. {label}')
    while True:
        choice = ask('Select mission number: ', options=[(str(index), label) for index, label in enumerate(labels, 1)]).strip()
        if choice.isdecimal() and 1 <= int(choice) <= len(missions):
            return missions[int(choice) - 1]
        print(f'Enter a number from 1 to {len(missions)}.')


def mission_goal(session, mission, checkpoint=None):
    """The destination is one of the mission's checkpoints: the last one unless adapter_config.checkpoint names another."""
    checkpoints = session.checkpoints(mission['slug'])
    if not checkpoints:
        raise ValueError(f"Mission {mission['slug']} has no checkpoints; use --goal-gps or --goal-image instead")
    if checkpoint is None:
        target = checkpoints[-1]
    else:
        target = next((item for item in checkpoints if int(item.get('sequence', 0)) == int(checkpoint)), None)
        if target is None:
            raise ValueError(f"Mission {mission['slug']} has no checkpoint {checkpoint}")
    return {'type': 'gps', 'latitude': float(target['latitude']), 'longitude': float(target['longitude']),
            'mission_slug': mission['slug'], 'checkpoint': int(target.get('sequence', len(checkpoints)))}


def select_rover_task(api, config):
    """Fine-tuning: the registered task for the chosen mission (prompting only among tasks of that mission)."""
    session = rover_session(config)
    settings = config.adapter_config
    if session is None or settings.get('goal_gps') is not None or settings.get('goal_image') is not None:
        return select_task(api, config.robot_type, config.test)
    try:
        mission = select_rover_mission(config, session)
    except NoAssignment as exc:
        # A bot without SDK-enabled missions: fall back to the Router's registered tasks (goal by coordinates).
        print(f'{exc}; choosing among the registered tasks instead.', flush=True)
        return select_task(api, config.robot_type, config.test)
    finally:
        session.close()
    tasks = api.request('GET', '/tasks?robot_id=' + quote(config.robot_type, safe='') + ('&test=true' if config.test else ''))['tasks']
    matching = [task for task in tasks if (task.get('goal') or {}).get('mission_slug') == mission['slug']]
    if not matching:
        raise NoAssignment(f"No Fine-tuning task is registered for mission {mission['slug']} "
                           f"(register it from its checkpoints, e.g. register-mission-task.sh {mission['slug']})")
    if len(matching) == 1:
        print(f"Task for mission {mission['slug']}: {matching[0]['instruction']}")
        return matching[0]['id']
    print(f"\nTasks for mission {mission['slug']}:")
    for index, task in enumerate(matching, 1):
        print(f"{index}. {task['instruction']}")
    while True:
        choice = ask('Select task number: ', options=[(str(index), task['instruction']) for index, task in enumerate(matching, 1)]).strip()
        if choice.isdecimal() and 1 <= int(choice) <= len(matching):
            return matching[int(choice) - 1]['id']
        print(f'Enter a number from 1 to {len(matching)}.')


def rover_goal(config):
    """Open Track destination: the chosen mission's checkpoint, or --goal-gps / --goal-image when given."""
    settings = config.adapter_config
    gps, image = settings.get('goal_gps'), settings.get('goal_image')
    if gps is None and image is None and config.test:
        gps = (0.0, 0.0)  # Synthetic trials need no real destination.
    if gps is None and image is None:
        session = rover_session(config)
        if session is None:
            raise ValueError('Open Track rover trials need --goal-gps LAT,LON or --goal-image PATH without a FrodoBots session')
        try:
            return mission_goal(session, select_rover_mission(config, session), settings.get('checkpoint'))
        finally:
            session.close()
    if gps is not None and image is not None:
        raise ValueError('Open Track rover trials take one of --goal-gps LAT,LON or --goal-image PATH, not both')
    mission = {'mission_slug': settings['mission_slug']} if settings.get('mission_slug') else {}
    if gps is not None:
        try:
            latitude, longitude = (float(value) for value in gps)
        except (TypeError, ValueError):
            raise ValueError('goal_gps must be latitude,longitude in degrees') from None
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError('goal_gps must be latitude,longitude in degrees')
        return {'type': 'gps', 'latitude': latitude, 'longitude': longitude, **mission}
    path = Path(image)
    with path.open('rb') as source:
        digest = sha256_stream(source).hex()
    return {'type': 'image', 'sha256': digest, 'file': path.name, **mission}


def rover_navigation(config):
    settings = config.adapter_config
    return {'timeout_s': int(settings.get('timeout_s', 300)), 'stopped_s': float(settings.get('stopped_s', 2))}


def optional_event(path, assignment_id, run_id, kind, **details):
    try:
        from .roboeval_shared import record_event
        return record_event(path, assignment_id, run_id, kind, **details)
    except Exception as error:
        print(f'RoboEval events incomplete: {error}. PK/result submission continues.', flush=True)
        try:
            save(path / 'shared-events-error.json', {'error': str(error),
                'error_type': type(error).__name__, 'incomplete': True})
        except Exception as report_error:
            print(f'Cannot persist event error report: {report_error}', flush=True)


def policy_stop_requested():
    return INTERRUPT.is_set()


async def run_trial(config, assignment, run, path, api, *, robot_factory=make_robot,
                    execute_action=True, confirm_live=None):
    # ZeroRPC/gevent connections must be created and used on the same OS thread.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='colosseum-robot') as executor:
        async def robot_call(function, *args, **kwargs):
            return await asyncio.get_running_loop().run_in_executor(
                executor, partial(function, *args, **kwargs)
            )

        task = assignment['task']
        recorder = None
        roboeval = None
        robot = None
        episode_ended = False
        def event(kind, **details):
            if getattr(config, 'roboeval_setup', ''):
                return optional_event(path, assignment['id'], run['id'], kind, **details)
        if getattr(config, 'roboeval_setup', ''):
            from .roboeval_sdk import require_feedback_capabilities
            require_feedback_capabilities(continuous=bool(config.roboeval_state_hz))
            roboeval = OptionalRecording(path)
        def prepare_recording():
            if roboeval is None:
                return
            try:
                if not execute_action:
                    raise ValueError('Complete RoboEval recording requires action execution')
                from .roboeval import RoboEvalRecorder
                # Heavy model preparation still precedes robot construction.
                roboeval.recorder = RoboEvalRecorder(path, config.roboeval_setup, hz=(getattr(config, 'roboeval_state_hz', 0) or config.control_hz),
                    continuous=bool(getattr(config, 'roboeval_state_hz', 0)),
                    identity=dict(assignment_id=assignment['id'], run_id=run['id'],
                                  task=task, robot_type=config.robot_type))
                roboeval.recorder.setup.validate_cameras(config.cameras)
            except Exception as error:
                roboeval.fail(error)
        local_mode = assignment.get('inference_mode', 'remote') == 'local'
        if local_mode:
            if not config.test and config.robot_type not in {'franka', 'yam', 'so101'}:
                raise ValueError('Local Policy evaluation currently supports robot_type: franka, yam or so101')
            from .local_policy import LocalPolicyClient
            joint_count, action_spaces = {
                'yam': (12, {'joint_position': 14, 'eef_abs_pose': 14}),
                'so101': (5, {'joint_position': 6}),
            }.get(config.robot_type, (7, {'joint_position': 8, 'joint_velocity': 8, 'cartesian_position': 7}))
            client = LocalPolicyClient(
                config, api_url(config), robot_type=config.robot_type,
                joint_count=joint_count, has_gripper=True, control_hz=config.control_hz,
                action_spaces=action_spaces,
            )
        else:
            prepare_recording()
            robot = await robot_call(robot_factory, config)
            if config.test:
                # Remote deployments carry no model spec; give the synthetic robot its real contract.
                from .adapters import remote_test_contract
                contract = remote_test_contract(config)
                if contract is not None and hasattr(robot, 'configure_model'):
                    await robot_call(robot.configure_model, contract)
            client_options = dict(robot_type=config.robot_type, joint_count=robot.joint_count,
                has_gripper=robot.has_gripper, control_hz=config.control_hz,
                action_spaces={robot.action_space_name: robot.action_dim},
                ping_interval=config.policy_ping_interval, ping_timeout=config.policy_ping_timeout)
            client = ColosseumClient(config.url, config.token, client_id='', **client_options)
        step = 0
        return_attempted = False
        return_confirmed = False
        try:
            if local_mode and not config.test and confirm_live is None:
                raise ProtocolError('Physical local trial requires operator confirmation before RobotEnv construction')
            options = {'before_start': confirm_live} if local_mode and not config.test else {}
            metadata = await client.connect(evaluation_run=run['id'], institution=config.institution, **options)
            native_mode = getattr(client, 'native_control_mode', 'joint_pos')
            # Local runs follow the assigned model's rate, so one session can run 15 and 30 Hz models.
            trial_hz = client.model.get('control_hz', config.control_hz) if local_mode else config.control_hz
            if type(trial_hz) is not int or trial_hz <= 0:
                raise ProtocolError('Assigned control_hz must be a positive integer')
            if local_mode:
                # Loading/confirmation may fail: do not leave a recording directory
                # behind until they succeed. Heavy setup still precedes motor power.
                prepare_recording()
                mode = native_mode
                if mode == 'eef_delta_pose' and not execute_action:
                    raise ValueError('SO101 EEF recording requires action execution to capture accepted joint commands')
                factory_options = {'action_space': client.model['action_space']}
                if mode == 'eef_delta_pose':
                    factory_options['control_mode'] = mode
                if 'depth' in getattr(client, 'observation_extras', ()):
                    # Only sent to the local Policy Server; recordings stay RGB.
                    factory_options['depth'] = True
                robot = await robot_call(robot_factory, config, **factory_options)
                prepare_trial = getattr(robot, 'prepare_for_trial', None)
                if prepare_trial is not None:
                    if not execute_action:
                        raise ValueError('YAM EE evaluation requires action execution')
                    await robot_call(prepare_trial, task['instruction'], run['id'])
                # Optional driver hook: a rig may start some models from their own home pose.
                prepare = getattr(robot, 'prepare_for_model', None)
                if prepare is not None and execute_action and not config.test:
                    start_pose = await robot_call(prepare, client.model)
                    if start_pose:
                        print(f'Moved to the start pose configured for {start_pose}.', flush=True)
            startup = getattr(robot, 'move_to_startup', None)
            if startup is not None and execute_action and not config.test:
                await startup(robot_call, INTERRUPT.is_set)
            if config.test and local_mode:
                await robot_call(robot.configure_model, client.model)
            # Navigation adapters read the goal and limits from the Router's task.
            prepare_task = getattr(robot, 'prepare_for_task', None)
            if prepare_task is not None:
                await robot_call(prepare_task, task)
            if robot.action_space_name not in metadata.action_spaces:
                raise ProtocolError('Assigned policy does not support this robot action space')
            if local_mode:
                save(path / 'policy.json', {'run_id': run['id'], 'model': client.model})
            if roboeval is not None:
                if robot.action_space_name != 'joint_position':
                    roboeval.fail(ValueError('RoboEval is currently supported by the deployed YAM VLA joint policies'))
                event('episode_start')
                await asyncio.to_thread(roboeval.start, robot)
            if config.recording:
                eef_control = robot.action_space_name == 'eef_abs_pose'
                save(path / 'recording-context.json', {
                    'robot_type': config.robot_type, 'fps': trial_hz,
                    'roboeval_state_hz': getattr(config, 'roboeval_state_hz', 0),
                    'action_space': 'joint_position' if eef_control else robot.action_space_name,
                    'execution_enabled': execute_action, 'test': config.test,
                    'roboeval_required': roboeval is not None,
                    'roboeval_shared_required': roboeval is not None,
                    'joint_step_mode': getattr(robot, 'joint_step_mode', None),
                    'native_control_mode': native_mode,
                    'action_recording': ('accepted_joint_commands_after_eef_ik'
                                         if local_mode and native_mode == 'eef_delta_pose'
                                         else 'post_ik_sent_joint_commands' if eef_control
                                         else 'policy_targets'),
                    'joint_max_step': config.adapter_config.get('joint_max_step')})
                record_cameras = trial_cameras(config, task)
                print(f"Recording cameras: {record_cameras} (Router task cameras: {task['cameras']})", flush=True)
                source_video = (bool(getattr(config, 'roboeval_state_hz', 0)) and roboeval is not None
                                and roboeval.recorder is not None and roboeval.error is None)
                recorder = TrialRecorder(path, record_cameras, **({'store_images': False} if source_video else {}))
                if roboeval is not None:
                    context_path = path / 'recording-context.json'
                    context = json.loads(context_path.read_text())
                    context['capture_clock_origin_monotonic_s'] = recorder.started
                    roboeval.call(save, context_path, context)

            print('Trial started. Press Enter to finish, or Ctrl-C to interrupt.')
            print('Recording enabled: frames are written by a background worker.' if recorder is not None
                  else 'Recording disabled.', flush=True)
            print(f'Action execution: {"enabled" if execute_action else "disabled"}.', flush=True)
            actions = None
            chunk_index = 0
            plan_done = False
            # Mobile bases run against a wall clock; arms keep their step limit unless the task sets one.
            navigation = task.get('navigation') or {}
            timeout_s = navigation.get('timeout_s', 300 if robot.action_space_name == 'base_velocity' else None)
            deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
            if getattr(robot, 'playback_mode', 'legacy') == 'linear' and execute_action:
                from .linear_trial import run_linear_trial
                step = await run_linear_trial(
                    robot=robot, client=client, config=config, task=task,
                    robot_call=robot_call, read_observation=read_observation,
                    stopped=policy_stop_requested, recorder=recorder, roboeval=roboeval,
                    event=event, local_mode=local_mode, deadline=deadline,
                    trace_path=path / 'control-trace.jsonl')
            else:
                while step < task['max_steps']:
                    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                        sys.stdin.readline()
                        if step > 0:
                            event('operator_finish_requested', control_step=step, source='client_stdin')
                            break
                    if INTERRUPT.is_set():
                        INTERRUPT.clear()
                        event('software_stop_requested', control_step=step, source='client_interrupt')
                        print('Trial interrupted by the operator.', flush=True)
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        print(f'Trial reached its {timeout_s}s navigation timeout.', flush=True)
                        break
                    started = time.monotonic()
                    current = await robot_call(read_observation, robot, step, 'step_start')
                    captured_at = time.monotonic()
                    if actions is None or chunk_index >= len(actions):
                        encoding = config.image_encoding
                        if encoding == 'png' and local_mode:
                            # Native PNG compression releases the GIL; don't block the
                            # asyncio stop/heartbeat handling during image preparation.
                            observation = await asyncio.to_thread(protobuf_observation, current,
                                instruction=task['instruction'], control_step=step, image_encoding=encoding)
                        else:
                            observation = protobuf_observation(current, instruction=task['instruction'], control_step=step, image_encoding='raw' if local_mode else config.image_encoding, jpeg_quality=config.jpeg_quality)
                        request_at = time.monotonic()
                        provenance = (roboeval.call(getattr(robot, 'roboeval_observation_timing', lambda: {}))
                                      if roboeval is not None else {}) or {}
                        call_id = f"{run['id']}:{step}"
                        try:
                            plan = await client.infer(observation, deadline_ms=config.deadline_ms)
                        except BaseException as inference_error:
                            event('inference', stamp=request_at, call_id=call_id,
                                observation_monotonic_s=captured_at, observation_started_monotonic_s=started,
                                action_ready_monotonic_s=None, observation_sources=provenance,
                                status='cancelled' if isinstance(inference_error, asyncio.CancelledError) else 'error',
                                error_type=type(inference_error).__name__, error=str(inference_error))
                            raise
                        ready_at = time.monotonic()

                        actions = action_chunk(plan, control_step=step, expected_dim=robot.action_dim)
                        if roboeval is not None:
                            event('inference', stamp=request_at, call_id=call_id, plan_id=plan.plan_id,
                                request_sequence=plan.request_sequence, start_step=plan.start_step,
                                observation_monotonic_s=captured_at, observation_started_monotonic_s=started,
                                action_ready_monotonic_s=ready_at, observation_sources=provenance,
                                executable_prefix_length=len(actions), status='ready')
                            roboeval.plan(plan, action_space=robot.action_space_name,
                                          executable_length=len(actions))
                        plan_done = bool(getattr(plan, 'done', False))
                        chunk_index = 0
                        begin_chunk = getattr(robot, 'begin_chunk', None)
                        if begin_chunk is not None:
                            await robot_call(begin_chunk)
                        print(f'Received action chunk at step {step}: {len(actions)} actions (execution {"enabled" if execute_action else "skipped"}).', flush=True)
                    action = actions[chunk_index]
                    if roboeval is not None:
                        roboeval.select(plan.plan_id, chunk_index, step)
                    eef_mode = local_mode and native_mode == 'eef_delta_pose'
                    if local_mode:
                        await client.before_action(step)
                    sent = await execute_robot_action_async(robot, action, step, robot_call, execute_action)
                    if sent is ACTION_EXECUTION_SKIPPED:
                        event('operator_finish_requested', control_step=step, source='ui_stop_before_execution')
                        break
                    executed_at = time.monotonic() if execute_action else None
                    if eef_mode:
                        # SO101 EEF: record the joint command the driver accepted after IK.
                        accepted = np.asarray(sent, dtype=np.float32)
                        if accepted.shape != (client.model['action_dim'],) or not np.isfinite(accepted).all():
                            raise ValueError('SO101 EEF driver did not report a valid accepted joint command')
                        if recorder is not None:
                            recorder.add(current, accepted, captured_at=captured_at)
                        path.mkdir(parents=True, exist_ok=True)
                        with (path / 'eef-actions.jsonl').open('a', encoding='utf-8') as target_log:
                            target_log.write(json.dumps({'step': step, 'eef_delta': np.asarray(action).tolist(),
                                                         'accepted_joint_command': accepted.tolist()}) + '\n')
                    elif recorder is not None:
                        if robot.action_space_name == 'eef_abs_pose':
                            if sent is None:
                                raise RuntimeError('YAM EE step returned no sent joint command')
                            recorder.add(current, sent, captured_at=captured_at, policy_action=action)
                        else:
                            if getattr(config, 'roboeval_state_hz', 0):
                                recorder.add(current, action, captured_at=captured_at,
                                             action_executed_monotonic_s=executed_at)
                            else:
                                recorder.add(current, action, captured_at=captured_at)
                    chunk_index += 1
                    step += 1
                    if plan_done:
                        print('Policy declared the task done; its stop command was executed.', flush=True)
                        break
                    # Include observation, inference and execution in the control period.
                    await asyncio.sleep(max(0, 1/trial_hz - (time.monotonic() - started)))
            if roboeval is not None and local_mode and hasattr(client, 'drain_recording'):
                try:
                    terminal = await client.drain_recording()
                    if terminal is not None:
                        roboeval.plan(pb.ActionPlan(plan_id=step + (1 << 63), start_step=step,
                            action_evidence_json=json.dumps(terminal).encode()),
                            action_space=robot.action_space_name, executable_length=0)
                except Exception as error:
                    roboeval.fail(error)
            if getattr(config, 'roboeval_state_hz', 0) and roboeval is not None:
                context['continuous_end_monotonic_s'] = time.monotonic()
                roboeval.call(save, context_path, context)
            event('episode_end', control_steps=step)
            episode_ended = True
            if recorder is not None:
                final_observation = await robot_call(robot.get_observation)
                recorder.add(final_observation)
                print('Finishing recording...', flush=True)
                await asyncio.to_thread(recorder.close)
            if roboeval is not None:
                await asyncio.to_thread(roboeval.close, complete=True)
            # Synthetic trials and observation-only runs never home.
            finish_robot = getattr(robot, 'finish_trial', None)
            if execute_action and not config.test and finish_robot is not None:
                return_attempted = True
                event('reset_start', reset_kind='robot_return')
                await finish_robot(robot_call)
                return_confirmed = True
                event('reset_end', reset_kind='robot_return', status='confirmed')
            if local_mode:
                await client.finish()
            else:
                await asyncio.to_thread(api.request, 'POST', f"/runs/{run['id']}/finish")
        except (Exception, asyncio.CancelledError) as trial_error:
            # YAM stays powered while recovering an ordinary trial error. Do not
            # mask the original failure or submit the failed run as successful.
            if (config.robot_type == 'yam' and execute_action and not config.test and not return_confirmed
                    and robot is not None and not getattr(robot, 'closed', False)):
                hold = getattr(robot, 'hold_for_recovery', None)
                if hold is not None:
                    if recorder is not None:
                        try:
                            await asyncio.to_thread(recorder.close)
                        except Exception:
                            print('Recording close failed during YAM recovery.', flush=True)
                    try:
                        if not return_attempted or isinstance(trial_error, asyncio.CancelledError):
                            print('YAM trial stopped: returning to zero before torque shutdown. '
                                  'Do not press Ctrl+C again; forced interruption may release torque.', flush=True)
                            try:
                                await robot.finish_trial(robot_call)
                            except Exception as return_error:
                                print(f'YAM return failed: {return_error}', flush=True)
                                if getattr(robot, 'closed', False):
                                    raise
                                await hold(robot_call)
                        else:
                            print(f'YAM return failed: {trial_error}', flush=True)
                            await hold(robot_call)
                    except asyncio.CancelledError:
                        # First Ctrl+C can arrive during recovery of an earlier
                        # ordinary error. Restart return instead of dropping torque.
                        print('YAM recovery interrupted: retrying return to zero. '
                              'Do not press Ctrl+C again; forced interruption may release torque.', flush=True)
                        try:
                            await robot.finish_trial(robot_call)
                        except Exception:
                            if getattr(robot, 'closed', False):
                                raise
                            await hold(robot_call)
                    except Exception as recovery_error:
                        print(f'YAM recovery failed; powered hold cannot be guaranteed: '
                              f'{recovery_error}', flush=True)
            raise
        finally:
            robot_cleanup_succeeded = False
            async def close_trial_robot():
                nonlocal robot_cleanup_succeeded
                await robot_call(robot.close)
                robot_cleanup_succeeded = True
            resources = [('Client', client.close)]
            if not episode_ended:
                event('episode_end', control_steps=step, status='interrupted')
            if roboeval is not None:
                resources.append(('RoboEval', partial(asyncio.to_thread, roboeval.close)))
            if robot is not None:
                resources.append(('Robot', close_trial_robot))
            if recorder is not None:
                resources.append(('Recorder', partial(asyncio.to_thread, recorder.close)))
            await close_resources(resources)
            # Reading full streams and certifying the training grid can hold the
            # GIL. Do it only after robot.close completed, never before homing.
            if getattr(config, 'roboeval_state_hz', 0) and episode_ended and robot_cleanup_succeeded:
                from .continuity_quality import assess_run
                await asyncio.to_thread(assess_run, path)


def export_recorded_run(config, assignment, run, folder, track, outcome, annotation=None):
    from .lerobot_export import export_trial
    run_path = folder / run['id']
    context_path = run_path / 'recording-context.json'
    if not context_path.exists():
        raise ValueError('This older recording lacks the context required for LeRobot export')
    context = json.loads(context_path.read_text())
    metadata = {'assignment_id': assignment['id'], 'run_id': run['id'],
        'side': run['side'], 'track': track, 'test': context['test'],
        'action_space': context['action_space'], 'execution_enabled': context['execution_enabled'],
        'native_control_mode': context.get('native_control_mode', 'joint_pos'),
        'action_recording': context.get('action_recording', 'policy_targets'),
        **({'goal': assignment['task']['goal']} if assignment['task'].get('goal') else {}),
        'institution': assignment.get('institution', config.institution),
        **({'country': assignment['country']} if assignment.get('country') else {}),
        'scene': assignment.get('scene', config.scene),
        'evaluator': assignment.get('evaluator', config.evaluator), 'outcome': outcome}
    manifest = json.loads((Path(folder) / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('task_difficulty') is not None:
        metadata.update(task_difficulty=manifest['task_difficulty'], task_difficulty_scale=10)
    if annotation is not None:
        metadata['roboeval_outcome'] = annotation
    cameras = trial_cameras(config, assignment['task'])
    if context.get('roboeval_state_hz'):
        # Preserve legacy exports when upgrading a previously recorded run.
        output = run_path
        marker = run_path / 'lerobot/meta/colosseum.json'
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved.get('delivery_profile') != 'yam-30hz-physical-v1':
                output = run_path / 'export_physical_30hz'
        dataset = export_trial(run_path, cameras, fps=30,
            robot_type=context['robot_type'], task=assignment['task']['instruction'],
            metadata=metadata, continuous_training_fps=30,
            export_destination=output / 'lerobot', omit_auxiliary_columns=True, training_delivery=True)
    else:
        dataset = export_trial(run_path, cameras, fps=context['fps'],
            robot_type=context['robot_type'], task=assignment['task']['instruction'], metadata=metadata)
    print(f'LeRobot dataset saved: {dataset}', flush=True)
    return dataset


def build_recorded_comparison(assignment, result, folder):
    """Resolve A/B model identity from each run's recorded policy receipt."""
    from .roboeval_feedback import build_comparison
    recorded_runs = []
    for run in assignment['runs']:
        recorded = dict(run)
        policy_path = Path(folder) / run['id'] / 'policy.json'
        if policy_path.is_file():
            policy = json.loads(policy_path.read_text())
            if (not isinstance(policy, dict) or policy.get('run_id') != run['id']
                    or not isinstance(policy.get('model'), dict) or not policy['model']):
                raise ValueError('Recorded policy identity is invalid for run ' + run['id'])
            recorded['model'] = policy['model']
        recorded_runs.append(recorded)
    return build_comparison({**assignment, 'runs': recorded_runs}, result)


def export_expanded_run(config, assignment, run, folder, result):
    """Used both at original confirmation and by the existing backfill command."""
    from .roboeval_feedback import outcome_for_run, single_run_outcome
    track = assignment['track']
    manifest_path = Path(folder) / 'manifest.json'
    document = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if 'b6' in document:
        result = {**result, 'b6': document['b6']}
    annotation = (outcome_for_run(build_recorded_comparison(assignment, result, folder), run['id']) if track == 'open'
                  else single_run_outcome(assignment, result, run['id']))
    return export_recorded_run(config, assignment, run, folder, track,
                               result['outcomes'][run['side']], annotation)


def expanded_recording(folder, assignment):
    """Use capture-time requirements even if the active config was changed later."""
    for run in assignment['runs']:
        context = Path(folder) / run['id'] / 'recording-context.json'
        if context.exists() and json.loads(context.read_text(encoding='utf-8')).get('roboeval_required'):
            return True
    return False


def finalize_recorded_datasets(config, assignment, folder, local):
    """Best effort after result confirmation; never changes the submitted result."""
    if not (getattr(config, 'roboeval_setup', '') or expanded_recording(folder, assignment)):
        return
    for run in assignment['runs']:
        try:
            export_expanded_run(config, assignment, run, folder, local['result'])
        except Exception as error:
            status = dict(complete=False, error_type=type(error).__name__, error=str(error))
            print(f"RoboEval dataset incomplete for {run['side']}: {error}. Result remains submitted.", flush=True)
        else:
            status = dict(complete=True)
        local.setdefault('dataset_exports', {})[run['id']] = status
        save(Path(folder) / 'manifest.json', local)


def select_task(api, robot, test=False):
    tasks = api.request('GET', '/tasks?robot_id=' + quote(robot, safe='') + ('&test=true' if test else ''))['tasks']
    if not tasks:
        raise NoAssignment('No Fine-tuning tasks available for this robot')
    print('\nAvailable Fine-tuning tasks:')
    for index, task in enumerate(tasks, 1):
        print(f"{index}. {task['instruction']}")
    while True:
        choice = ask('Select task number: ', options=[(str(index), task['instruction']) for index, task in enumerate(tasks, 1)]).strip()
        if choice.isdecimal() and 1 <= int(choice) <= len(tasks):
            return tasks[int(choice) - 1]['id']
        print(f'Enter a number from 1 to {len(tasks)}.')


def prompt_task_difficulty():
    while True:
        try:
            return difficulty(ask('Task difficulty (1-10; 1 easiest, 10 hardest): ').strip(), required=True)
        except ValueError as exc:
            print(str(exc))


def run_evaluation(config, *, track=None, resume=None, abort=None, execute_action=True):
    track = track or config.track or None
    if config.robot_type == ROVER_TYPE and not (resume or abort):
        config = rover_bot(config)
    api = EvalAPI(config)
    root = Path(config.evaluation_dir).resolve()
    task_id = None
    try:
        if abort:
            reason = ask('Reason for interrupted evaluation: ').strip()
            if not reason:
                raise ValueError('A reason is required')
            print(api.request('POST', f'/assignments/{abort}/abort', {'reason': reason}))
            return
        if resume:
            assignment = api.request('GET', f'/assignments/{resume}')
            track = assignment['track']
            if track == 'fine-tuning':
                task_id = assignment['task']['id']
        else:
            previous = api.request('POST', '/reset')
            if previous.get('discarded'):
                print('Previous incomplete evaluation closed. Starting a new evaluation.')
            if track is None:
                while track not in {'open', 'fine-tuning'}:
                    value = ask('Evaluation track [1: Open / 2: Fine-tuning]: ', options=[('1', 'Open'), ('2', 'Fine-tuning')]).strip().lower()
                    track = {'1': 'open', '2': 'fine-tuning', 'open': 'open', 'fine-tuning': 'fine-tuning'}.get(value)
            assignment = None
        while True:
            if STOP.is_set() and assignment is None:
                STOP.clear()
                print('Session stopped by the operator.', flush=True)
                return
            if assignment is None:
                if track == 'fine-tuning' and task_id is None:
                    try:
                        task_id = (select_rover_task(api, config) if config.robot_type == ROVER_TYPE
                                   else select_task(api, config.robot_type, config.test))
                    except NoAssignment as exc:
                        print(str(exc)); return
                instruction = (config.instruction or ask('Instruction: ').strip()) if track == 'open' else ''
                if track == 'open' and not instruction.strip():
                    raise ValueError('instruction cannot be empty')
                scene = config.scene or (ask('Scene / setup: ').strip() if track == 'open' else '')
                mode = 'local' if config.policy_server_url else 'remote'
                request = {'robot_id': config.robot_type, 'track': track,
                    'instruction': instruction, 'scene': scene, 'evaluator': config.evaluator, 'institution': config.institution.strip(),
                    **({'country': config.country.strip().upper()} if config.country.strip() else {}),
                    'inference_mode': mode, 'test': config.test, 'recording': config.recording, 'max_steps': config.max_trial_steps,
                    'cameras': list(config.cameras), **({'task_id': task_id} if track == 'fine-tuning' else {})}
                if config.robot_type == ROVER_TYPE and track == 'open':
                    # Open Track rover trials name their destination; Fine-tuning tasks registered one.
                    request['goal'] = rover_goal(config)
                    request['navigation'] = rover_navigation(config)
                    request['max_steps'] = request['navigation']['timeout_s'] * config.control_hz
                try:
                    assignment = api.request('POST', '/next', request)
                except NoAssignment as exc:
                    print(str(exc)); return
            if bool(assignment.get('recording', True)) != config.recording:
                raise ValueError('Assignment recording flag differs from config; restore the original setting to resume')
            if bool(assignment.get('test', False)) != config.test:
                raise ValueError('Assignment test flag differs from config; finish or abort before switching')
            if assignment.get('inference_mode', 'remote') == 'local' and not config.policy_server_url:
                raise ValueError('This assignment requires policy_server_url in the config')
            folder = root / assignment['id']
            manifest = folder / 'manifest.json'
            local = json.loads(manifest.read_text()) if manifest.exists() else {'assignment': assignment, 'outcomes': {}, 'uploaded': []}
            save(manifest, local)
            task = assignment['task']
            print(f"\nTask: {task['instruction']}")
            if assignment['state'] == 'completed':
                if config.recording and local.get('result'):
                    finalize_recorded_datasets(config, assignment, folder, local)
                print('Already submitted.'); return
            if assignment['state'] != 'pending':
                raise RuntimeError('This assignment is closed')
            if set(task['cameras']) - set(config.cameras):
                raise ValueError('Required task cameras are missing from robot config')
            for run in assignment['runs']:
                run_path = folder / run['id']
                if (run_path / 'recording-disabled.json').exists():
                    raise RuntimeError('This older diagnostic run cannot be resumed; restart the client for a new evaluation')
                if run['state'] == 'assigned':
                    if (run_path / 'frames.jsonl').exists():
                        raise RuntimeError('Existing recording found; inspect this interrupted run instead of overwriting it')
                    ask(f"\n{run['side']}: restore the scene to its initial setup, then press Enter to start.",
                        options=[('', 'Start trial')])
                    options = {'execute_action': execute_action}
                    if assignment.get('inference_mode', 'remote') == 'local' and not config.test:
                        def confirm_live(model, prepared_task):
                            print(
                                f"Prepared model: {model['url']}@{model['revision']} "
                                f"({model['action_space']})."
                            )
                            print(
                                f"Maximum control steps: "
                                f"{prepared_task.get('max_steps', task.get('max_steps'))}."
                            )
                            if config.robot_type == 'yam':
                                print('YAM initialization enables position control; shutdown releases motor torque.')
                            elif config.robot_type == 'so101':
                                print('SO101 initialization enables motor torque; shutdown returns to the '
                                      'start pose, then releases torque.')
                            else:
                                print('RobotEnv initialization may reset the robot before any model action.')
                            return yes_no('Confirm this physical trial may initialize the robot and start')
                        options['confirm_live'] = confirm_live
                    asyncio.run(run_trial(config, assignment, run, run_path, api, **options))
                elif run['state'] != 'finished':
                    raise RuntimeError(f"Run {run['side']} was interrupted; restart the client for a new evaluation")
                if (run_path / 'recording-disabled.json').exists():
                    raise RuntimeError('This diagnostic run cannot be submitted; restart the client for a new evaluation')
                if run['side'] not in local['outcomes']:
                    if config.robot_type == ROVER_TYPE:
                        local['outcomes'][run['side']] = rover_score(run['side'])
                    elif track == 'open':
                        partial = progress(run['side'])
                        local['outcomes'][run['side']] = {'success': partial == 1.0, 'partial_success': partial}
                    else:
                        local['outcomes'][run['side']] = {'success': yes_no(f"{run['side']} succeeded?"),
                            'partial_success': progress(run['side'])}
                    save(manifest, local)
                if config.recording:
                    from .lerobot_export import export_trial
                    value = local.get('task_difficulty')
                    if value is None and not exported_difficulties(folder, local):
                        value = prompt_task_difficulty()
                    set_difficulty(folder, local, value)
                    save(manifest, local)
                    if not (getattr(config, 'roboeval_setup', '') or expanded_recording(folder, assignment)):
                        export_recorded_run(config, assignment, run, folder, track, local['outcomes'][run['side']])
            if 'result' not in local:
                preference = None
                if track == 'open':
                    while preference not in {'A', 'B', 'tie'}:
                        value = ask('Preference (A/B/tie): ', options=[('A', 'A'), ('B', 'B'), ('tie', 'Tie')]).strip()
                        preference = 'tie' if value.lower() == 'tie' else value.upper()
                local['result'] = {'outcomes': local['outcomes'], 'preference': preference,
                    'feedback': ask('Feedback (optional): ').strip() if track == 'open' else ''}
                save(manifest, local)
            if 'b6' in local:
                from .roboeval_b6 import validate_b6
                validate_b6(assignment, local['b6'], required=True)
            api.request('POST', f"/assignments/{assignment['id']}/result", local['result'])
            local['submitted'] = True; save(manifest, local)
            print('Evaluation result submitted.', flush=True)
            if config.recording:
                finalize_recorded_datasets(config, assignment, folder, local)
            if config.recording and config.skip_upload:
                print('Dataset upload skipped. Recordings remain local. '
                      f'Upload later with colosseum-upload-dataset <config> --evaluation-id {assignment["id"]}', flush=True)
            elif config.recording:
                print('Uploading saved recordings. The result is already published.', flush=True)
            for run in assignment['runs']:
                run_path = folder / run['id']
                if config.recording and not config.skip_upload:
                    if (getattr(config, 'roboeval_setup', '') or expanded_recording(folder, assignment)) and not local.get('dataset_exports', {}).get(run['id'], {}).get('complete'):
                        continue
                    from .dataset_paths import exported_dataset
                    dataset = exported_dataset(run_path, local.get('dataset_exports', {}).get(run['id']))
                    # The server checks each object on retry; local flags alone do not prove durability.
                    try:
                        api.upload_dataset(run['id'], dataset)
                    except (Exception, KeyboardInterrupt) as exc:
                        print(f'Dataset upload deferred ({type(exc).__name__}). The result is published and recordings remain local. '
                              f'Retry with colosseum-upload-dataset <config> --evaluation-id {assignment["id"]}', flush=True)
                        return
                    local.setdefault('datasets_uploaded', {})[run['id']] = True
                    save(manifest, local)
                    print('LeRobot dataset uploaded and verified.', flush=True)
            if config.recording and not config.skip_upload:
                print('Videos and result submitted.')
            elif not config.recording:
                print('Evaluation result submitted (recording disabled).')
            if track == 'open' and not yes_no('Continue with the next evaluation?'):
                return
            assignment = None
    except (Exception, KeyboardInterrupt):
        if 'assignment' in locals() and assignment:
            if 'local' in locals() and local.get('submitted'):
                print('Result already submitted. Recordings remain local for dataset backfill.')
            else:
                print('Saved locally. Use --resume to submit this evaluation; a normal restart closes it and starts a new one.')
        raise
    finally:
        api.close()
