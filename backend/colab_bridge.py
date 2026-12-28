"""FastAPI bridge for an already-loaded Wan 2.1 pipeline in Google Colab.

In the notebook, import this module after the working `pipe` has been assembled:
    import sys
    sys.path.insert(0, "/content/RIKSDO-Studio/backend")
    import colab_bridge
    colab_bridge.configure(pipe)
    colab_bridge.start()
"""
import os
import threading
import traceback
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/content/riksdo_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv("API_KEY", "")
HEIGHT = int(os.getenv("WAN_HEIGHT", "480"))
WIDTH = int(os.getenv("WAN_WIDTH", "832"))
FRAMES = int(os.getenv("WAN_FRAMES", "41"))
STEPS = int(os.getenv("WAN_STEPS", "30"))
GUIDANCE = float(os.getenv("WAN_GUIDANCE", "5.0"))
FPS = int(os.getenv("WAN_FPS", "16"))

app = FastAPI(title="RIKSDO Studio Colab Wan Bridge", version="1.0.0")
_jobs = {}
_jobs_lock = threading.Lock()
_generation_lock = threading.Lock()
_pipe = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=1200)
    negative_prompt: str = Field(
        default="low quality, blurry, distorted, flicker, watermark",
        max_length=1200,
    )
    seed: Optional[int] = None


def configure(pipeline):
    """Attach the Wan pipeline already loaded in the Colab process."""
    global _pipe
    _pipe = pipeline


def _auth(key):
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def _generate(job_id, body):
    try:
        import torch
        from diffusers.utils import export_to_video

        with _jobs_lock:
            _jobs[job_id].update(status="running", message="Generating with loaded Wan 2.1")
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
        if body.seed is not None:
            generator.manual_seed(body.seed)

        # The pipeline remains the exact Colab T4 pipeline, including its NF4
        # text encoder, FP16 transformer group-offload hooks and CPU VAE.
        with _generation_lock:
            result = _pipe(
                prompt=body.prompt,
                negative_prompt=body.negative_prompt,
                height=HEIGHT,
                width=WIDTH,
                num_frames=FRAMES,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                generator=generator,
            )
            frames = result.frames[0]
            target = OUTPUT_DIR / f"{job_id}.mp4"
            export_to_video(frames, str(target), fps=FPS)

        with _jobs_lock:
            _jobs[job_id].update(
                status="completed",
                message="Video ready",
                video=f"/v1/videos/{job_id}",
            )
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id].update(
                status="failed",
                message=str(exc),
                error=traceback.format_exc()[-12000:],
            )


@app.get("/health")
def health():
    return {
        "service": "riksdo-studio-wan-colab",
        "status": "ok",
        "model_loaded": _pipe is not None,
        "gpu_available": __import__("torch").cuda.is_available(),
    }


@app.post("/v1/videos")
def create_video(body: GenerateRequest, x_api_key: Optional[str] = Header(default=None)):
    _auth(x_api_key)
    if _pipe is None:
        raise HTTPException(status_code=503, detail="Wan pipeline is not attached")
    if not _generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Wan is busy generating another video")
    _generation_lock.release()

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "message": "Waiting for Wan GPU",
            "video": None,
        }
    thread = threading.Thread(target=_generate, args=(job_id, body), daemon=True)
    thread.start()
    return {"id": job_id, "status": "queued"}


@app.get("/v1/videos/{job_id}")
def get_video_job(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    _auth(x_api_key)
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.get("/v1/videos/{job_id}/file")
def download_video(job_id: str):
    # The Android Media3 player does not attach the API-key header. The UUID job
    # path acts as an unguessable, per-video download token.
    target = OUTPUT_DIR / f"{job_id}.mp4"
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Video is not ready")
    return FileResponse(target, media_type="video/mp4", filename=f"riksdo-{job_id}.mp4")


def start(host="0.0.0.0", port=8000):
    """Start Uvicorn in a background thread; returns the thread."""
    import uvicorn
    thread = threading.Thread(
        target=lambda: uvicorn.run(app, host=host, port=port, log_level="info"),
        daemon=True,
    )
    thread.start()
    return thread
