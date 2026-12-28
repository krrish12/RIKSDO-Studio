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

## Connect the existing Colab Wan 2.1 runtime

The Colab bridge does **not** download or reload model weights. It attaches to the
already-loaded `pipe` object from the RIKSDO Wan 2.1 T4 setup, preserving the
NF4 UMT5 encoder, FP16 transformer group-offload configuration and CPU VAE.

After the Wan setup cell has successfully created `pipe`, run:

```python
%cd /content
!git clone https://github.com/krrish12/RIKSDO-Studio.git
!pip -q install fastapi "uvicorn[standard]" pydantic
import os, secrets, sys, time
os.environ["API_KEY"] = secrets.token_urlsafe(32)
os.environ["WAN_HEIGHT"] = "480"
os.environ["WAN_WIDTH"] = "832"
os.environ["WAN_FRAMES"] = "41"
os.environ["WAN_STEPS"] = "30"
os.environ["WAN_GUIDANCE"] = "5.0"
os.environ["WAN_FPS"] = "16"
sys.path.insert(0, "/content/RIKSDO-Studio/backend")
import colab_bridge
colab_bridge.configure(pipe)
server_thread = colab_bridge.start(port=8000)
time.sleep(3)
print("API key:", os.environ["API_KEY"])
print("Local health: http://127.0.0.1:8000/health")
```

To expose the temporary Colab server, install and start a Cloudflare Quick Tunnel
in a separate cell (the public URL changes when the runtime restarts):

```bash
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared
!cloudflared tunnel --url http://localhost:8000
```

Copy the HTTPS trycloudflare.com URL into RIKSDO Studio's backend URL setting and
enter the API key printed by the first cell. Keep the Colab runtime running while
using the app. The tunnel and GPU API stop when Colab disconnects or is reclaimed.
The API key is private: do not post it in screenshots, GitHub, or public chats.

The bridge defaults to 480x832, 41 frames and 30 steps. Change these environment
values before starting the server if the T4 run needs a smaller test configuration.
