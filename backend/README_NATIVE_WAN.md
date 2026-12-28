# Native Wan 2.1 runtime for RIKSDO Studio

RIKSDO pins the official [Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1) repository as a Git submodule at `backend/wan2.1`. The pinned upstream revision is `9737cba9c1c3c4d04b33fcad41c111989865d315`. This links the original source at a fixed revision rather than copying upstream source files into this repository.

The FastAPI worker imports the original `wan.WanT2V` class directly, constructs the T2V-1.3B pipeline, calls its `generate()` method, and uses Wan's own `cache_video()` utility to write the MP4. It no longer launches `generate.py` as a subprocess.

## Checkout

Clone with submodules enabled:

```bash
git clone --recurse-submodules https://github.com/krrish12/RIKSDO-Studio.git
cd RIKSDO-Studio
```

If already cloned:

```bash
git submodule update --init --recursive
```

The backend defaults `WAN_SOURCE_DIR` to `backend/wan2.1`. Override it only when you intentionally keep the upstream source elsewhere.

## Model checkpoint directory

Set `WAN_MODEL_DIR` to a complete **native Wan 2.1 T2V 1.3B** checkpoint directory. The original 1.3B configuration expects:

- `models_t5_umt5-xxl-enc-bf16.pth`
- `Wan2.1_VAE.pth`
- The 1.3B transformer `.safetensors` checkpoint at the model directory's top level
- The `google/umt5-xxl` tokenizer files available to Transformers

A Diffusers-format folder with only configuration files or Git LFS pointer files is not a usable checkpoint. The source submodule does not include model weights. Do not commit model weights or generated videos to GitHub.

## Runtime dependencies

Install a CUDA-compatible PyTorch/torchvision build appropriate for the GPU runtime first. Then install `backend/requirements.txt` and the upstream Wan requirements from `backend/wan2.1/requirements.txt`. Avoid replacing a working Colab CUDA/PyTorch installation with an arbitrary wheel.

## Environment

```bash
WAN_MODEL_DIR=/path/to/Wan2.1-T2V-1.3B
WAN_HEIGHT=480
WAN_WIDTH=832
WAN_FRAMES=41
WAN_STEPS=30
WAN_GUIDANCE=6.0
WAN_SHIFT=8.0
WAN_DEVICE_ID=0
OUTPUT_DIR=/path/to/riksdo-outputs
API_KEY=replace-with-a-long-random-secret
```

The backend accepts one generation job at a time. It loads the original WanT2V pipeline in-process, keeps T5 on CPU, enables model offloading, and marks a job complete only after a non-empty MP4 is produced. Custom negative prompts are passed to Wan's native `n_prompt` argument.

## API

- `GET /health` reports whether source and model directories exist.
- `POST /v1/videos` accepts `{"prompt":"...","negative_prompt":"...","seed":123}`.
- `GET /v1/videos/{job_id}` returns job status.
- `GET /v1/videos/{job_id}/file` streams the completed MP4.

Pass the API key in the `X-API-Key` header when `API_KEY` is configured.

A Colab runtime is temporary: the API and GPU stop when that runtime disconnects. This repository integration does not create a persistent hosted GPU service. End-to-end GPU inference still requires a complete model checkpoint and a successful runtime test.
