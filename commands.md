# Docker commands for SO-101 Bench (Isaac Sim 5.1)

## Prerequisites

- Docker Engine with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- Access to the NVIDIA NGC registry (the Isaac Sim base image `nvcr.io/nvidia/isaac-sim:5.1.0` is public, but you may need to log in):

```bash
docker login nvcr.io
# username: $oauthtoken
# password: <your NGC API key>
```

- ~50 GB free disk space for the image and build cache.
- An NVIDIA RTX GPU with a recent driver (Isaac Sim 5.1 requires driver >= 580.x).

## 1. Build the image

Run from the repository root (directory containing the `Dockerfile`):

```bash
docker build --pull -t so101-bench:5.1 .
```

Optional: pin a different Isaac Lab 2.3 patch release (default `v2.3.2`):

```bash
docker build --pull \
    --build-arg ISAACLAB_VERSION=v2.3.2 \
    -t so101-bench:5.1 .
```

The build clones Isaac Lab 2.3 into `/workspace/IsaacLab`, installs the repo into
`/workspace/so101_bench`, installs Python dependencies, and downloads the ~2 GB
USD asset bundle from Hugging Face. It takes a while (20-60 min depending on
network speed).

## 2. Verify the image

```bash
docker run --rm --gpus all so101-bench:5.1 \
    bash -lc '~/IsaacLab/isaaclab.sh -p -c "import isaaclab, isaaclab_tasks, so101_bench; print(\"OK\")"'
```

Check GPU visibility:

```bash
docker run --rm --gpus all so101-bench:5.1 nvidia-smi
```

## 3. Run an evaluation episode headlessly

Start a policy server on the host (example with Galaxea 0.5, port 8000), then
run the simulator in the container. With `--network=host` the container reaches
`localhost:8000` on the host:

```bash
docker run --rm -it --gpus all --network=host \
    -v "$(pwd)/outputs:/workspace/so101_bench/outputs" \
    -e OMNI_KIT_ACCEPT_EULA=YES \
    so101-bench:5.1 \
    bash -lc '~/IsaacLab/isaaclab.sh -p scripts/molmoact2_eval.py --headless \
        --episodes_jsonl tasks/val_set.jsonl \
        --episode_layouts_jsonl tasks/layouts/val_set_layouts.jsonl \
        --policy_port 8000 --action_horizon 15 --history_ticks 1 \
        --policy_cameras overhead,wrist \
        --use_overhead_init false --use_wrist_init false \
        --joint_frame lerobot \
        --camera_snapshot_key "" --episode_skip_key "" \
        --camera_snapshot_stdin false --terminal_control_stdin false \
        2>&1 | tee outputs/val_eval.log'
```

## 4. Interactive shell

```bash
docker run --rm -it --gpus all --network=host \
    -v "$(pwd):/workspace/so101_bench" \
    so101-bench:5.1 bash
```

## 5. Score an evaluation log

```bash
docker run --rm so101-bench:5.1 \
    bash -lc '~/IsaacLab/isaaclab.sh -p scripts/score_eval.py \
        --tasks tasks/val_set.jsonl --log outputs/val_eval.log'
```

Or on the host if you have Python 3.11+ available:

```bash
python scripts/score_eval.py --tasks tasks/val_set.jsonl --log outputs/val_eval.log
```

## 6. Publish the image for Vast.ai

Vast.ai pulls images from a registry, so push the built image to Docker Hub
(repository must be public):

```bash
docker build --pull -t <dockerhub_user>/so101-bench:5.1 .
docker login
docker push <dockerhub_user>/so101-bench:5.1
```

See `vast_ai_guide.md` for the full Vast.ai + WebRTC streaming walkthrough.

## Notes

- The `--gpus all` flag and the NVIDIA runtime are required at **run** time; the
  build itself does not need a GPU.
- `--network=host` is the simplest way to talk to a policy server running on
  the host. Otherwise, use `-e SO101_POLICY_HOST=host.docker.internal` or the
  host IP with `--policy_host`.
- If you want the LeRobot evaluation plugin (`integrations/lerobot`), it needs
  Python >= 3.12, so install it in a separate host/venv environment and point
  `ISAACLAB_SH` at `~/.IsaacLab/isaaclab.sh`; alternatively exec the server
  inside this container. It is not installed in this image.
- To rebuild without cache after changing dependencies: `docker build --no-cache -t so101-bench:5.1 .`
