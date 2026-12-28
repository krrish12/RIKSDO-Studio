# RIKSDO Studio

Independent Android client and native Wan 2.1 text-to-video backend.

- Android application ID: `com.riksdostudio.ai`
- Android: Kotlin, Jetpack Compose, Media3
- Backend: FastAPI calling the original Wan 2.1 T2V 1.3B `generate.py`
- The model runs on a GPU host; the Android device is the client.

## Repository layout

- `android/` — Android Studio project
- `backend/` — FastAPI inference service and native Wan runtime instructions

## Native Wan backend

The backend now uses the original Wan 2.1 source implementation, not the Diffusers `WanPipeline` wrapper. Extract your supplied `Wan2.1-main.zip` and set `WAN_SOURCE_DIR` to the folder containing `generate.py`. Set `WAN_MODEL_DIR` to the original Wan 2.1 T2V 1.3B checkpoint directory.

The model directory needs the original transformer checkpoint files, `Wan2.1_VAE.pth`, and `models_t5_umt5-xxl-enc-bf16.pth`. The tokenizer configured upstream as `google/umt5-xxl` must also be available to Transformers. The source ZIP does not contain checkpoint weights. No model weights or generated videos are stored in this repository.

See [backend/README_NATIVE_WAN.md](backend/README_NATIVE_WAN.md) for setup, runtime dependencies, environment variables and API details.

## Start the API

On a Linux GPU runtime with compatible CUDA/PyTorch and the Wan source and weights already available:

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Set `WAN_SOURCE_DIR`, `WAN_MODEL_DIR`, and a private `API_KEY` before starting. The API accepts a prompt at `POST /v1/videos`, returns job status at `GET /v1/videos/{job_id}`, and streams the finished MP4 at `GET /v1/videos/{job_id}/file`. Only one generation job runs at a time.

A Colab GPU runtime and its tunnel are temporary and stop when the runtime disconnects. This repository does not create a persistent hosted GPU service. Do not expose an unauthenticated inference server publicly.

## Android setup

Open the `android/` folder in Android Studio, let Gradle sync, then run the `app` configuration. Set the backend URL in the app's Settings screen. For a local emulator, use `http://10.0.2.2:8000`; for a phone, use the reachable LAN or HTTPS tunnel URL of the GPU host.

## Current scope

The first milestone implements text-to-video job submission, status polling and MP4 playback. Image-to-video, timeline editing, audio, captions and export presets are not included yet.

## Verification status

The backend integration code is committed. A real native Wan GPU generation test still requires the source directory, checkpoint weights and a compatible GPU runtime to be present. Android build success does not prove that GPU inference is running.
