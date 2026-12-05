# RL169 local YAM evaluation (RTX 5090)

Uses TensorRT FP8, no DFlash2, five-action chunks at 30 Hz and client-owned
asynchronous lookahead. Joint targets are interpolated at 200 Hz. Sampling:
text temperature 0.1/top-k 10; action temperature 0.6/top-k 25.

## 1. Start the model server

Requires NVIDIA driver 580+, Docker with NVIDIA Container Toolkit, a 32 GB GPU,
and enough disk for the image (about 66 GB unpacked, plus download/build space).
The tested server used about 18.3 GB VRAM after warmup; usage grows with context.

```bash
nvidia-smi
docker run --rm --gpus all ubuntu nvidia-smi
docker login -u tonghez   # an authorized Docker Hub account/token
IMAGE=tonghez/omni-model-yam:rl169-robocolosseum-linear-20261204
docker pull "$IMAGE"
docker run -d --name omni-rl169 --restart unless-stopped --gpus all \
  --shm-size=8g -p 127.0.0.1:8202:8202 "$IMAGE"
docker logs -f omni-rl169  # wait for event: ready; Ctrl-C only exits log viewing
curl --fail http://127.0.0.1:8202/health
```

The image includes model weights and the updated HTTP service. No checkpoint
conversion is needed. Legacy HTTP scheduling is retained; the bridge config below
explicitly requests the new client-pipelined contract. If using a different GPU
host, forward port 8202 to the robot host over SSH.

## 2. Install both matching client-side repositories

Linux, Python 3.12, `uv`, Git, C/C++ build tools, and ffmpeg are required.
The policy bridge is separate from the GPU model server and must use this branch.

```bash
git clone -b feat/linear-chunk-playback https://github.com/Tonghe-Zhang/robocolosseum-client.git
git clone -b feat/linear-chunk-playback https://github.com/Tonghe-Zhang/robocolosseum-policy-server.git
cd robocolosseum-client
uv venv --python 3.12
uv pip install --python .venv/bin/python -e '.[yam,gui]' \
  -e '../robocolosseum-policy-server[yam]'
printf 'scikit-build-core<0.10\n' > /tmp/yam-build-constraints.txt
uv pip install --python .venv/bin/python --build-constraint /tmp/yam-build-constraints.txt \
  'i2rt @ git+https://github.com/i2rt-robotics/i2rt.git@120c3c81400171174604e503943f8d1ebc891058'
cp configs/robot.yam-linear.yaml.example configs/robot.yam-linear.yaml
```

Edit the copied robot config: enter **your** three camera serials, CAN channel
names, calibrated gripper limits/offsets and validated joint bounds. Null
calibration values intentionally block hardware startup. See [YAM setup](yam.md).
Bring both CAN interfaces up at 1 Mbps using your rig's setup. Stop any other
robot controller before starting this client.

## 3. Open the evaluation UI

Run from the client checkout:

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
.venv/bin/python scripts/eval_gui.py \
  --config configs/robot.yam-linear.yaml \
  --server-dir ../robocolosseum-policy-server \
  --server-config "$PWD/configs/policy-server.rl169-linear.yaml" \
  --offline --port 8770
```

Open http://127.0.0.1:8770, check the server, enter the task instruction, and use
the existing readiness/start controls. The two offline model aliases refer to
the same checkpoint. Set the trial step limit in the UI/config intentionally:
the example's 800 steps corresponds to about 26.7 seconds of policy actions,
excluding inference holds and homing.

Startup ramps each arm to J3 +20°, J4 −20° (other joints zero), with grippers
open, before inference. Confirm this pose is appropriate for your rig. Use the
UI stop/finish control to end a trial. Completion drains accepted actions; terminal
zero sentinels are never executed. Each new session explicitly resets model history.
After returning home, the grippers open. Stop the UI only when the arms are supported.

Cameras capture 1280×720: top crop (160,180,960,540); wrists downscale to 640×360.
Recording includes actions/states plus an asynchronous `control-trace.jsonl`
with 200 Hz targets/feedback and request timing. See [controller details](linear-playback.md).
To release GPU memory after testing: `docker stop omni-rl169`.
