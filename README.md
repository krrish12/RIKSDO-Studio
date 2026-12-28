# RIKSDO Studio

Independent Android client and self-hosted Wan 2.1 text-to-video backend.

- Android application ID: `com.riksdostudio.ai`
- Android: Kotlin, Jetpack Compose, Media3
- Backend: FastAPI + Diffusers Wan 2.1 T2V 1.3B
- The model runs on a GPU host; the Android device is the client.

## Repository layout

- `android/` — Android Studio project
- `backend/` — FastAPI inference service

## Backend setup

Use a Linux GPU machine with a compatible PyTorch/CUDA, Diffusers and Transformers installation. Set `WAN_MODEL_DIR` to the local Diffusers-format Wan 2.1 T2V 1.3B model directory. The backend does not download model weights automatically.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --host 0.0.0.0 --port 8000
```

For a Colab runtime, the API process and any tunnel URL are temporary and stop when the runtime disconnects. Do not expose an unauthenticated inference server to the public internet.

## Android setup

Open the `android/` folder in Android Studio, let Gradle sync, then run the `app` configuration. Set the backend URL in the app's Settings screen. For a local emulator, use `http://10.0.2.2:8000`; for a phone, use the reachable LAN or HTTPS tunnel URL of the GPU host.

## Current scope

The first milestone implements text-to-video job submission, status polling and MP4 playback. Image-to-video, timeline editing, audio, captions and export presets are not included yet.

## Verification status

Source files are committed, but Android APK compilation and real Wan GPU inference must be verified in their respective Android SDK and GPU environments. No model weights are stored in this repository.
