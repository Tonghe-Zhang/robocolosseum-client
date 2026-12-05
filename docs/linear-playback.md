# YAM linear chunk playback

Enable in the client robot YAML:

```yaml
adapter_config:
  playback_mode: linear
```

Retain the rig's existing calibration, bounds, startup
pose. `playback_mode: legacy` (the default) preserves the original runner. Linear
mode requires a 30 Hz joint-position model producing 14-dimensional chunks with at least two rows; this model emits five.
Observation-only evaluations still use the legacy runner.

The interpolation implementation is copied from deploy-anything commit
43789ad9548784dc927f90cd342b30b19b8ae740, via the RoboCurve client port. See
`src/colosseum_client/playback/NOTICE` and `LICENSE`. Only NumPy is required;
there is no deploy-anything import, installation, checkout, or runtime dependency.

## Execution

- A dedicated command thread samples the copied controller at 200 Hz. Policy
  knots remain 30 Hz; the model is not asked for 200 Hz actions.
- One request is issued when each chunk starts, predicting the next chunk while
  the current five knots play. At most one request and one successor are queued.
- Cameras have independent acquisition threads using the existing client
  ContinuousCamera cache. Serialization and inference do not run on the command
  thread. Frame recording remains optional.
- Timely successors interpolate across chunk boundaries. A late successor uses
  the remaining final interval. Missing the deadline holds the bounded last
  extrapolated target; recovery uses the copied one-period blend. Initial startup
  uses the core's bounded bootstrap ramp.
- Homing to the configured startup pose uses the same bounded bootstrap at
  200 Hz, replacing the legacy 0.15 rad/s ramp. Already-in-tolerance poses skip
  the ramp. Physical arrival is still checked before inference; 100 ms is not
  guaranteed for large moves or closed grippers.
- Stop is checked directly in the command thread, including the existing UI's
  finish flag. The worker is joined before cancellation cleanup and homing.
  Errors propagate to the existing trial cleanup. A new trial owns a new playback
  queue. The separately configured policy-server reset remains required for KV
  cache isolation.
- Command deadline misses are logged, rate limited to one message per second.
  Python threads are not a hard real-time guarantee and have no CPU pinning here.

## Deliberate boundaries / validation still needed

This ports the client playback, not the entire deploy-anything stack. The selected hardware profile sets Kp=[80,80,80,10,10,10,10] and
Kd=[5,5,5,1.5,1.5,1.5,0.5], gripper force 20 N and effort window 20 ms,
matching the deployed tonghe/voice-io YAML. SDK gravity compensation remains
enabled with its existing factors; encoder calibration is unchanged. Linear mode ignores legacy joint_max_step / joint_step_mode and uses the
vendored measured-motion monitor instead: arm velocity 6 rad/s for 20 ms,
command/feedback separation 1 rad for 50 ms, and feedback staleness 100 ms.
A fault latches gravity compensation plus damping, blocks further position
commands and automatic recovery homing, and requires shutdown/restart. The
operator must support the arms before acknowledging torque release. Legacy
mode retains its original clipping. Joint position bounds, finite-value checks,
and normalized gripper bounds remain enforced. The Docker server still
owns IK, action decoding, model history, and reasoning. Its HTTP API does not expose explicit reasoning/subtask events. The paired
current-observation server contract below forwards completion and stationary-arm
metadata and restores native 720p capture.

The observation for a successor is read from cached images and current joints
when the chunk-start event is handled (nominal 2 ms poll, subject to scheduling),
not atomically before the first motor write. Frame source timestamps remain
available through observation_timing. This is not an exact camera/command
synchronization guarantee. Terminal five-row chunks are drained, and then the
existing finish/homing flow runs. Non-multiple-of-five step budgets stop before
accepting a chunk that would exceed the budget.

With ordinary recording, rows are policy knots paired with the request's actual
observation. Enable RoboEval continuous recording to inspect actual sampled and
bounded commands. Do not interpret policy knots as measured motion.

Hardware-free tests cover cross-chunk continuity, late-arrival interpolation,
deadline hold, command independence from inference waits, stop during inference,
and cleanup. Live timing and motion comparison is still required before claiming
complete equivalence with deploy-anything.

### Current-observation server contract

The aligned local deployment enables `client_pipelined: true` on the YAM HTTP
adapter. This requires the patched model service acknowledging
`execution: client_pipelined` and echoing `observation_seq`. The service returns
that observation's result; only this client's playback schedules lookahead.
Legacy server-side async scheduling remains available when the option is absent.

A terminal response drains already accepted playback and ends the trial; its
zero sentinel is never sent to the motors. Optional `stationary_arms` metadata
is carried in ActionPlan field 12 and passed to the vendored settling logic.
Both the policy bridge and client must include this protocol extension.

The rig config selects `capture_width: 1280` and `capture_height: 720` in
`adapter_config`. The bridge's `[yam]` extra supplies OpenCV for the exact
INTER_AREA preprocessing: top crop (160,180,960,540), wrists half-size 640x360.
Prepared images are accepted by the model server without a second crop.
Legacy native 640x480 input is still supported. No JPEG conversion is added.

Each recorded linear trial writes `control-trace.jsonl`: requests/responses,
200 Hz sent targets, latest measured joint position/velocity/effort, tick lateness,
playback boundaries and underflows. The writer is bounded and asynchronous.
Reasoning can still exceed the five-step action window; playback holds after
its bounded extrapolation rather than manufacturing further actions.
