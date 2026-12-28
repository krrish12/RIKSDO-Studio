# Native Wan 2.1 runtime for RIKSDO Studio

This backend runs the **original Wan 2.1 T2V 1.3B source implementation** through its `generate.py` entry point. It does not use the Diffusers `WanPipeline` wrapper.

## Required directories

Extract the supplied `Wan2.1-main.zip` so that the directory containing `generate.py` is available, for example:

- `/content/Wan2.1-main/generate.py`
- `/content/Wan2.1-main/wan/`

Set:

- `WAN_SOURCE_DIR=/content/Wan2.1-main`
- `WAN_MODEL_DIR=/content/Wan2.1-T2V-1.3B`

The model directory must contain the original Wan 1.3B transformer checkpoint files, `Wan2.1_VAE.pth`, and `models_t5_umt5-xxl-enc-bf16.pth`. The tokenizer referenced by the upstream Wan config must also be available to Transformers (the config uses `google/umt5-xxl`).

**The source ZIP does not contain these model weights.** Do not commit model weights or generated videos to GitHub.

## Runtime dependencies

Install a CUDA-compatible PyTorch build for the GPU runtime first. Then install the backend and the native Wan runtime dependencies:

```bash
pip install -r backend/requirements.txt
pip install opencv-python "diffusers>=0.31" "transformers>=4.49" "tokenizers>=0.20.3" "accelerate>=1.1.1" tqdm imageio easydict ftfy imageio-ffmpeg "numpy>=1.23.5,<2"
```

Wan's attention module can use FlashAttention when available and has a fallback implementation. Do not install a random PyTorch/CUDA wheel over an already working Colab GPU environment.

## Environment

```bash
WAN_SOURCE_DIR=/content/Wan2.1-main
WAN_MODEL_DIR=/content/Wan2.1-T2V-1.3B
WAN_HEIGHT=480
WAN_WIDTH=832
WAN_FRAMES=41
WAN_STEPS=30
WAN_GUIDANCE=6.0
WAN_SHIFT=8.0
WAN_FPS=16
OUTPUT_DIR=/content/riksdo-outputs
API_KEY=replace-with-a-long-random-secret
```

The backend starts one generation job at a time. It uses the original Wan command-line generator with CPU T5 placement and model offloading enabled to reduce GPU memory pressure. Generation is not considered ready until an MP4 file exists and has non-zero size.

## API

- `GET /health` reports whether source and checkpoint directories exist.
- `POST /v1/videos` accepts `{"prompt":"...","seed":123}`.
- `GET /v1/videos/{job_id}` returns job status.
- `GET /v1/videos/{job_id}/file` streams the completed MP4.

Pass the API key in the `X-API-Key` header when `API_KEY` is configured.

A running Colab session is temporary: the API and GPU stop when that runtime disconnects. This integration does not create a persistent hosted GPU service.
