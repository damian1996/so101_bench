# Running SO-101 Bench on Vast.ai with WebRTC streaming and G0.5

This guide covers renting a GPU on [Vast.ai](https://vast.ai), running the
SO-101 Bench Isaac Sim environment from the Docker image built by this repo's
`Dockerfile`, watching it through Isaac Sim's built-in **WebRTC livestreaming**,
and recording a few rollouts with **G0.5 (GalaxeaVLA)**, the policy of choice here.
G0.5's processor lives in the gated `OpenGalaxea/G05` repository, so you need to
log into Hugging Face with an account that has accepted its license.

---

## 0. TL;DR

1. Build and push the image from this repo to Docker Hub (Vast pulls images from
   Docker Hub; it cannot build a local Dockerfile).
2. Rent 1x **RTX 4090 / RTX 3090 / L40S** (must be RTX: Isaac Sim needs RT cores
   and WebRTC needs NVENC; **A100/H100 do not work**) on a host with NVIDIA
   driver **580.x**.
3. Open two "identity" ports on the instance:
   `-p 70000:70000/tcp -p 70001:70001/udp`. Read the actual port numbers from
   `$VAST_TCP_PORT_70000` / `$VAST_UDP_PORT_70001`; inside the container those
   numbers are both the listen and the public port, so WebRTC ICE negotiation
   works through Vast's NAT.
4. Launch Isaac Sim with `--livestream 2` and pass
   `--/app/livestream/publicEndpointAddress=$PUBLIC_IPADDR`,
   `--/app/livestream/port=$VAST_TCP_PORT_70000`,
   `--/app/livestream/fixedHostPort=$VAST_UDP_PORT_70001`.
5. Connect with **Isaac Sim WebRTC Streaming Client 2.0.0+** (the one with
   Server / Signal Port / Stream Port fields) to `PUBLIC_IPADDR`, signal port
   `$VAST_TCP_PORT_70000`, stream port `$VAST_UDP_PORT_70001`.
6. To inspect without any model, run `molmoact2_eval.py --hold_init` or
   `--inspect_initial_scene`, or `random_agent.py`. For real rollouts, set up the
   **G0.5 server** (section 3b) and run `molmoact2_eval.py --record_dataset`.

---

## 1. Build and push the Docker image

Build locally as described in `commands.md`, then push to Docker Hub:

```bash
docker build --pull -t <dockerhub_user>/so101-bench:5.1 .
docker login
docker push <dockerhub_user>/so101-bench:5.1
```

Notes:

- The image is large (the Isaac Sim base alone is tens of GB). Pushing it to
  Docker Hub the first time uploads all base layers as well; this is slow but is
  done once and can be reused by every instance. The repository must be
  **public** (or private with registry credentials configured on Vast).
- The `Dockerfile` also installs `openssh-server` (with generated host keys and
  root key login), which Vast's SSH launch mode expects, plus `cmake`,
  `ninja-build`, `tmux`, `screen`, `rsync`, `jq`, used below.
- If you prefer not to push the whole image, you can rent a plain Ubuntu/CUDA
  image and repeat the `Dockerfile` `RUN` commands over SSH. The image route is
  much more reliable and reproducible.

---

## 2. Rent an instance on Vast.ai

### Prerequisites

- A Vast.ai account with credits.
- The Vast CLI:

```bash
pip install vastai
vastai set api-key <YOUR_VAST_API_KEY>
```

### Which GPU?

| GPU | OK? | Why |
|---|---|---|
| RTX 4090 (24 GB), RTX 3090 (24 GB), L40S (48 GB), RTX 5090 (32 GB), RTX A6000 (48 GB) | Yes | RT cores for Isaac Sim + NVENC for WebRTC; the authors validated G0.5 on an RTX 3090 (24 GB, shared with Isaac Sim) |
| A100, H100, H200 | **No** | No RT cores (Isaac Sim unsupported) and no NVENC (WebRTC impossible) |
| RTX 4080 / 4070 etc. | Not really | Isaac Sim needs 16 GB minimum; with G0.5 + Isaac Sim on one GPU use 24 GB+. Prefer 48 GB L40S if available |

Driver requirement: Isaac Sim 5.1 is validated with Linux driver **580.65.06**
(R580 branch). Avoid hosts on 590/595 branches (reported crashes with Isaac Sim
5.1). Check the offer's `driver_version` and verify after connecting with
`nvidia-smi`.

### Find an offer

```bash
vastai search offers 'gpu_name in [RTX_4090,RTX_3090,L40S,RTX_5090] num_gpus=1 disk_space>=100 reliability>0.98 driver_version>=580' \
    --order 'dph_total'
```

Pick an offer with a 580.x driver, enough disk (100 GB is comfortable; the image
+ G0.5 checkpoint ~7 GB + outputs fit in ~60-80 GB), and `direct_port_count>=1`
for direct SSH. The console UI shows the same fields and lets you filter
similarly.

### Create the instance

Using the CLI (replace `OFFER_ID` and the image name):

```bash
export OFFER_ID=<offer id from search>
export IMAGE=<dockerhub_user>/so101-bench:5.1

vastai create instance $OFFER_ID $IMAGE \
    --disk 100 \
    --ssh --direct \
    --label so101-bench \
    --env "-p 70000:70000/tcp -p 70001:70001/udp" \
    --onstart-cmd "mkdir -p /run/sshd && chmod 700 /run/sshd && env | grep -E '^(VAST_|PUBLIC_IPADDR|CONTAINER_)' >> /etc/environment && echo 'set -a; source /etc/environment; set +a' >> /root/.bashrc"
```

Or in the web UI: create a template with image `$IMAGE`, launch mode **SSH**,
disk 100 GB, and Docker options:

```text
-p 70000:70000/tcp -p 70001:70001/udp
```

What the ports mean:

- `-p 70000:70000/tcp` asks Vast for an **identity port**: it picks a random
  public TCP port `P_TCP` and forwards it 1:1 to the *same number* inside the
  container. The number is exposed as `$VAST_TCP_PORT_70000`.
- `-p 70001:70001/udp` does the same for the WebRTC media (UDP) port; the number
  is `$VAST_UDP_PORT_70001`.
- Normal ports (`-p 49100:49100`) are NATed to a *different* random external
  port, which breaks WebRTC (the server advertises port 49100 in its ICE
  candidates while the internet sees another port). Identity ports above 70000
  avoid this because the server binds the public port number itself.

Remember: **self-mapped ports are raw forwards with no Vast authentication**;
don't run anything sensitive on them, and destroy the instance when done.

### Connect and check

```bash
vastai show instance $CONTAINER_ID        # shows ssh url / mapped ports
vastai ssh-url $CONTAINER_ID
ssh -p <ssh_port> root@<public_ip>
```

On the instance:

```bash
nvidia-smi                       # driver must be 580.x, GPU must be RTX
env | grep -E 'VAST_|PUBLIC_IPADDR'
```

If the `VAST_*` variables are missing in your SSH session, load them from the
container's PID 1 environment:

```bash
set -a; source /proc/1/environ; set +a
```

You should see something like:

```text
PUBLIC_IPADDR=203.0.113.10
VAST_TCP_PORT_22=40123
VAST_TCP_PORT_70000=41234
VAST_UDP_PORT_70001=41235
```

---

## 3. Launch Isaac Sim with WebRTC streaming

The repo scripts use Isaac Lab's `AppLauncher`, whose `--livestream 2` flag
enables WebRTC streaming. Because `--livestream 2` does not set the endpoint
address/ports itself, pass them through `--kit_args` using the Vast identity
ports:

```bash
cd /workspace/so101_bench

export PUBLIC_IP="$PUBLIC_IPADDR"
export SIG_PORT="$VAST_TCP_PORT_70000"
export MEDIA_PORT="$VAST_UDP_PORT_70001"
export KIT_STREAM_ARGS="--/app/livestream/publicEndpointAddress=$PUBLIC_IP --/app/livestream/port=$SIG_PORT --/app/livestream/fixedHostPort=$MEDIA_PORT --/app/livestream/minHostPort=$MEDIA_PORT --/app/livestream/maxHostPort=$MEDIA_PORT"
```

Typical output to expect in the log:

```text
[INFO][AppLauncher]: Input keyword argument `livestream=2` has implicitly overridden the environment variable `HEADLESS=0` to True.
...
Isaac Sim Full Streaming App is loaded.
```

Queue it in `tmux` so it survives an SSH disconnect:

```bash
tmux new -s sim
```

### 3a. Look at the environments with no policy at all

List registered tasks (headless, no streaming needed):

```bash
~/IsaacLab/isaaclab.sh -p scripts/list_envs.py
# So101Bench-Bin-v0, So101Bench-Mixed-v0, So101Bench-NamedBin-v0,
# So101Bench-NextTo-v0, So101Bench-Between-v0, So101Bench-Move-v0, ...
```

Inspect the initial scene of the first validation episode (no policy server
needed, physics is not stepped; logs the object poses and waits until killed):

```bash
~/IsaacLab/isaaclab.sh -p scripts/molmoact2_eval.py \
    --livestream 2 --kit_args "$KIT_STREAM_ARGS" \
    --episodes_jsonl tasks/val_set.jsonl \
    --episode_layouts_jsonl tasks/layouts/val_set_layouts.jsonl \
    --inspect_initial_scene
```

To watch a few episodes reset and hold the initial pose without any model,
replace `--inspect_initial_scene` with `--hold_init --num_episodes 3`:

```bash
~/IsaacLab/isaaclab.sh -p scripts/molmoact2_eval.py \
    --livestream 2 --kit_args "$KIT_STREAM_ARGS" \
    --episodes_jsonl tasks/val_set.jsonl \
    --episode_layouts_jsonl tasks/layouts/val_set_layouts.jsonl \
    --hold_init --num_episodes 3
```

To see the robot move without a model, run the random agent on one task
(random actions, not a meaningful policy, but good for checking rendering and
camera views):

```bash
~/IsaacLab/isaaclab.sh -p scripts/random_agent.py \
    --task So101Bench-Bin-v0 --enable_cameras \
    --livestream 2 --kit_args "$KIT_STREAM_ARGS"
```

Camera-only inspection (no viewport/streaming needed): `scripts/view_wrist_camera.py`
saves overhead/wrist frames to `logs/camera_view/`.

### 3b. Gather rollouts with G0.5 (GalaxeaVLA)

G0.5 (`5hadytru/so101_bench_G0.5_full_fine_tune`, based on `OpenGalaxea/G05`
`g05-base`) is an autoregressive VLA built on Qwen3.5-2B. Its serving code is
`scripts/g05_server.py`, which imports GalaxeaVLA helpers, so it needs its own
venv (Python 3.10, torch 2.7.1 cu128) on the instance. It must share the RTX GPU
with Isaac Sim (this is what the authors validated on a 3090).

#### 3b.1 Hugging Face access and token handling (gated repo)

`OpenGalaxea/G05` is a **gated** repository. Handling it requires three things:
access approval, a token, and keeping the token out of the image.

1. Log in at <https://huggingface.co/OpenGalaxea/G05> and accept/request access
   to the gated repository (`OpenGalaxea/G05`). Wait until access is approved;
   otherwise `hf download` fails with
   `Access to model OpenGalaxea/G05 is restricted...`.
2. Create a **read** token at <https://huggingface.co/settings/tokens>.
3. Only these files are needed from the gated repo (~0.5 GB):
   `qwen3_5_2b_base_processor/*` and `action_tokenizer.pt`. The fine-tuned
   checkpoint `5hadytru/so101_bench_G0.5_full_fine_tune` is public and needs no
   token. You do **not** need the 11 GB `g05-base/` or the other variants.

Pass the token to the instance in one of these ways (pick one):

- **Recommended: log in interactively on the instance.** The token is stored
  only in `/root/.cache/huggingface/token` inside that container:

  ```bash
  export HF_HOME=/root/.cache/huggingface
  unset HF_TOKEN
  /root/g05/GalaxeaVLA/.venv/bin/hf auth login      # paste the token at the prompt
  # non-interactive equivalent:
  # /root/g05/GalaxeaVLA/.venv/bin/hf auth login --token hf_xxx
  ```

- **Environment variable.** Export it in your SSH session (or pass it with
  Vast's `-e HF_TOKEN=...` / account-level environment variables):

  ```bash
  export HF_TOKEN=hf_xxx
  ```

  Vast custom env vars are not automatically inherited by SSH sessions, so
  export it in the session where you run the downloads. Avoid putting the
  token into `--onstart-cmd`, which is stored in the instance metadata.

**Never put the token in the Dockerfile via `ARG` or `ENV`** — build arguments
and environment variables are recorded in image history and would leak the
token to anyone who pulls the image.

Once the files are downloaded (step 3b.3), run the server with
`HF_HUB_OFFLINE=1` (shown in 3b.4) so no token or network access is needed at
inference time. The token and HF cache persist on the instance across
`vastai stop` / `vastai start`; if you **destroy** the instance, you need to
re-download and re-authenticate on the next one (or keep the cache on a
persistent volume/cloud storage).

**Optional: bake the gated files into the image.** If you really want them in
the image, use a BuildKit secret mount rather than `ARG`/`ENV`:

```dockerfile
# syntax=docker/dockerfile:1
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN=$(cat /run/secrets/hf_token) \
    /root/g05/GalaxeaVLA/.venv/bin/hf download OpenGalaxea/G05 \
        --revision e312be81e90c56a55bcb26b57429bd39a335b449 \
        --include 'action_tokenizer.pt' 'qwen3_5_2b_base_processor/*' \
        --local-dir /root/g05/GalaxeaVLA/checkpoints
```

```bash
docker build --secret id=hf_token,src=$HOME/.cache/huggingface/token \
    -t <dockerhub_user>/so101-bench:5.1 .
```

Two caveats: the G0.5 weights/processor are under the **G0.5 Community License
(non-commercial)**, so redistributing an image with them baked in on Docker Hub
may violate its terms — check the license first; and it makes the image larger
and harder to update. That is why the default `Dockerfile` leaves the gated
download to runtime; nothing else is required beyond your HF login and accepted
access.

#### 3b.2 GalaxeaVLA inference environment (preinstalled in the image)

The Docker image already contains everything for G0.5 at
`/root/g05/GalaxeaVLA`:

- GalaxeaVLA pinned at commit `89f2322`;
- a `uv` venv with Python 3.10 and `torch==2.7.1` (cu128), `flash-attn-4`,
  `flash-linear-attention`, and the rest of `uv.lock`;
- the authors' FA2 fallback patch (`scripts/G05_fine_tuning/patches/galaxeavla_89f2322.patch`)
  and the prebuilt FlashAttention-2 wheel for GPUs below sm90
  (RTX 3090/4090/L40S; A100 is below sm90 too);
- `fastapi` and `uvicorn[standard]` for `scripts/g05_server.py`.

Verify it on the instance (this is all you need to check):

```bash
mkdir -p /root/weights /root/.cache/huggingface
/root/g05/GalaxeaVLA/.venv/bin/python -c \
    "import torch, g05, fastapi; print(torch.__version__, torch.cuda.is_available())"
```

If you built the image before this was added to the `Dockerfile`, rebuild and
re-push it (`docker build --pull ...` / `docker push ...`), or run the commands
from `scripts/G05_fine_tuning/setup_local_server.sh` once on the instance.

Note that the model weights and processor are intentionally **not** in the
image: `OpenGalaxea/G05` is gated and requires your HF token at runtime (and
baking the 7 GB checkpoint would make every image update heavy).

#### 3b.3 Log in to Hugging Face and download the files

Complete the access approval and token setup from 3b.1 first, then:

```bash
export HF_HOME=/root/.cache/huggingface
unset HF_TOKEN
/root/g05/GalaxeaVLA/.venv/bin/hf auth login      # paste a read token with access to OpenGalaxea/G05
# (if `hf` is not found, use: /root/g05/GalaxeaVLA/.venv/bin/huggingface-cli login)
# Alternatively export HF_TOKEN=hf_xxx in this shell instead of logging in.

# Gated processor + action tokenizer (~0.5 GB) go into the GalaxeaVLA checkpoints dir
# because the saved config references the repo-relative path
#   checkpoints/qwen3_5_2b_base_processor
/root/g05/GalaxeaVLA/.venv/bin/hf download OpenGalaxea/G05 \
    --revision e312be81e90c56a55bcb26b57429bd39a335b449 \
    --include 'action_tokenizer.pt' 'qwen3_5_2b_base_processor/*' \
    --local-dir /root/g05/GalaxeaVLA/checkpoints

# Fine-tuned SO-101 Bench G0.5 checkpoint (~7.3 GB, public)
/root/g05/GalaxeaVLA/.venv/bin/hf download 5hadytru/so101_bench_G0.5_full_fine_tune \
    --local-dir /root/weights/g05

# sanity check of layout
ls /root/g05/GalaxeaVLA/checkpoints/qwen3_5_2b_base_processor
ls /root/weights/g05/checkpoints/model_state_dict.pt /root/weights/g05/.hydra/config.yaml
```

You do **not** need `g05-base/` (11 GB) or the other fine-tuned variants from
`OpenGalaxea/G05`.

#### 3b.4 Start the G0.5 policy server

```bash
tmux new -s g05
export HF_HOME=/root/.cache/huggingface HF_HUB_OFFLINE=1
cd /root/g05/GalaxeaVLA
/root/g05/GalaxeaVLA/.venv/bin/python /workspace/so101_bench/scripts/g05_server.py \
    --repo /root/g05/GalaxeaVLA \
    --ckpt_path /root/weights/g05/checkpoints/model_state_dict.pt \
    --mode ar --replan_steps 15 --port 8000
# detach with Ctrl-b then d
```

- `--mode ar` is the leaderboard setting (autoregressive action-token decoding;
  `--mode flow` is the alternative flow-matching head).
- `--replan_steps 15` must match `--action_horizon 15` on the evaluator.
- The server loads the processor from
  `checkpoints/qwen3_5_2b_base_processor` relative to `--repo` and the action
  tokenizer from the checkpoint's run dir (`/root/weights/g05`), so keep both
  in the places created above.

Check that it is up:

```bash
curl -s http://localhost:8000/act
# {"status":"ok","repo_id":"/root/weights/g05/checkpoints/model_state_dict.pt","norm_tag":"g05",...}
```

Now run 5 validation episodes with the G0.5 leaderboard settings
(`--action_horizon 15 --history_ticks 1 --joint_frame lerobot`, cameras
`overhead,wrist`, no init frames), streaming the viewport and recording the
rollouts. Open a second SSH session (or a new tmux window):

```bash
cd /workspace/so101_bench
mkdir -p outputs

# Recompute the streaming args if this is a fresh SSH session
set -a; source /etc/environment 2>/dev/null || true; set +a
export KIT_STREAM_ARGS="--/app/livestream/publicEndpointAddress=$PUBLIC_IPADDR --/app/livestream/port=$VAST_TCP_PORT_70000 --/app/livestream/fixedHostPort=$VAST_UDP_PORT_70001 --/app/livestream/minHostPort=$VAST_UDP_PORT_70001 --/app/livestream/maxHostPort=$VAST_UDP_PORT_70001"

tmux new -s sim
~/IsaacLab/isaaclab.sh -p scripts/molmoact2_eval.py \
    --livestream 2 --kit_args "$KIT_STREAM_ARGS" \
    --episodes_jsonl tasks/val_set.jsonl \
    --episode_layouts_jsonl tasks/layouts/val_set_layouts.jsonl \
    --num_episodes 5 \
    --policy_port 8000 --action_horizon 15 --history_ticks 1 \
    --policy_cameras overhead,wrist \
    --use_overhead_init false --use_wrist_init false \
    --joint_frame lerobot \
    --camera_snapshot_key '' --episode_skip_key '' \
    --camera_snapshot_stdin false --terminal_control_stdin false \
    --record_dataset --repo_id so101_bench_g05_rollouts \
    --repo_root outputs/g05_rollouts --dataset_vcodec auto \
    2>&1 | tee outputs/g05_eval.log
```

Notes:

- `--dataset_vcodec auto` is faster than the default AV1 (`libsvtav1`) and is
  fine for local viewing; use the default if you plan to merge with the
  reference dataset. The recorded LeRobot dataset is under
  `outputs/g05_rollouts/` with mp4 videos per camera under `videos/`.
- GPU memory: G0.5 bf16 is ~7 GB plus activations, Isaac Sim ~6-10 GB. The
  authors validated G0.5 on a 24 GB RTX 3090 sharing the GPU with Isaac Sim.
  If you hit OOM, rent a 48 GB L40S (or run the server on a second GPU with
  `--device cuda:1` and a 2-GPU instance).
- The first server start takes a while (weights load); wait for the
  `Application startup complete` log before starting the evaluator.
- Score the full validation run later on any machine with
  `python scripts/score_eval.py --tasks tasks/val_set.jsonl --log outputs/g05_eval.log`
  (scores are only meaningful over all 135 episodes).
- Before killing the simulator, stop the G0.5 server (`tmux attach -t g05`,
  Ctrl-C) and the simulator (`tmux attach -t sim`, Ctrl-C).

Download the recorded rollouts:

```bash
# on your local machine
scp -P <ssh_port> -r root@<public_ip>:/workspace/so101_bench/outputs/g05_rollouts ./
scp -P <ssh_port> root@<public_ip>:/workspace/so101_bench/outputs/g05_eval.log ./
```

---

## 4. Connect with the WebRTC Streaming Client

On your local machine:

1. Download the **latest** Isaac Sim WebRTC Streaming Client (version **2.0.0** or
   newer) from
   <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html>.
   The older 1.1.5 client hardcodes ports 49100/47998 and has no port fields —
   it will **not** work with Vast's random identity ports. Check that your client
   shows **Server**, **Signal Port** and **Stream Port** fields.
   - Linux: `chmod +x isaacsim-webrtc-streaming-client-*.AppImage`; on Ubuntu
     22.04+ install `libfuse2` (`sudo apt install libfuse2`) and run it.
   - Windows: run the `.exe` (allow it through the firewall if prompted).
   - macOS: open the `.dmg` and drag the app to Applications.
2. Enter:
   - **Server**: `$PUBLIC_IPADDR` (plain IP, no `https://` or `:port`)
   - **Signal Port**: `$VAST_TCP_PORT_70000`
   - **Stream Port**: `$VAST_UDP_PORT_70001`
   - Resolution: e.g. `1280x720`
3. Click **Connect**. It can take 30-60 s after Isaac Sim reports
   `Isaac Sim Full Streaming App is loaded.`

If you see a black screen or the connection stalls:

- Verify both ports are open from your local machine: TCP to `PUBLIC_IP:SIG_PORT`
  (`nc -vz`) and that `ss -ltnup` inside the instance shows Isaac Sim listening
  on both `SIG_PORT/tcp` and `MEDIA_PORT/udp`.
- Make sure `publicEndpointAddress` is the exact public IP, not `0.0.0.0` or
  `127.0.0.1`.
- Make sure the GPU has NVENC (not A100/H100).
- Make sure the client is 2.0.0+ with separate port fields, and that the ports
  match the identity ports (internal == external).
- Only one client can connect to an Isaac Sim 5.1 instance at a time.
- Fallback if streaming cannot connect: run the same commands with `--headless`
  (no `--livestream`) and use `--record_dataset`; the resulting mp4 videos are
  written to the container and can be downloaded over SSH.

---

## 5. Can I pause a Vast.ai GPU without paying?

**Short answer: you can stop the GPU billing, but not the disk storage billing.**
There is no truly free pause where your instance and data stay intact.

| Action | Command | GPU/rental billing | Disk/storage billing | Data |
|---|---|---|---|---|
| Stop / pause | `vastai stop instance <ID>` | **Stopped** | **Continues** (per allocated GB per second) | Preserved |
| Start again | `vastai start instance <ID>` | Resumes if the GPU is still free | Continues | Preserved |
| Destroy | `vastai destroy instance <ID>` | Stopped | **Stopped** | **Permanently deleted** |

Details to plan around:

- A stopped instance releases its GPU. When you restart it, the instance enters
  `SCHEDULING` and waits for a matching GPU on that host; the GPU may have been
  rented to someone else, so restarting can take a long time or never happen.
  If the host no longer has the GPU, you may need to destroy and create a new
  instance on another host.
- Storage is billed on the **allocated disk size**, not used space, and the disk
  size is fixed at creation. Storage prices vary by host and can be higher on
  stopped instances; check the offer's `$/GB/hr` storage price. Rough example:
  an 80 GB disk at $0.20/GB-month is about $0.02/hr (~$0.50/day) while stopped.
- Vast's documentation states: "Stopping an instance does not avoid storage
  costs." An `offline` state (host disconnected) is not something you control.
- If your balance hits zero, Vast stops instances and storage is scheduled for
  deletion (a small grace period may apply). With a saved card it may charge
  automatically.
- Expired/limited rentals can be deleted 48 h after expiration.

Practical recommendation for this workflow:

- Everything except the G0.5 venv/checkpoint (~15 GB, mostly re-downloadable
  with the commands above) and your outputs lives in the Docker image (stored on
  Docker Hub, not on the instance). Download `outputs/` first, then **destroy**.
- Use **stop** only for short gaps (minutes to a few hours) when you want to keep
  the exact same machine/GPU and avoid re-downloading the image and setting up
  GalaxeaVLA again. Even then the GPU may not be available on restart.
- Keep the disk allocation minimal (e.g., 80-100 GB) to keep stopped storage
  charges low.
- Interruptible/preemptible Vast instances are cheaper but can be stopped by
  the host at any time; fine for quick inspection, riskier for long recordings.

---

## 6. Cleanup checklist

```bash
# On the instance: copy off anything you want
scp -P <ssh_port> -r root@<public_ip>:/workspace/so101_bench/outputs ./

# Stop billing completely (deletes the instance disk)
vastai destroy instance <CONTAINER_ID>
```

Your image remains on Docker Hub, so the next run only needs a new instance
from the same image.
