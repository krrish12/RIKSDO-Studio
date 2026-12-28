import os
import uuid
import threading
import traceback
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

MODEL_DIR = os.getenv("WAN_MODEL_DIR", "")
TRANSFORMER_DIR = os.getenv("WAN_TRANSFORMER_DIR", "")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./outputs")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv("API_KEY", "")
HEIGHT = int(os.getenv("WAN_HEIGHT", "480"))
WIDTH = int(os.getenv("WAN_WIDTH", "832"))
FRAMES = int(os.getenv("WAN_FRAMES", "41"))
STEPS = int(os.getenv("WAN_STEPS", "30"))
GUIDANCE = float(os.getenv("WAN_GUIDANCE", "5.0"))

app = FastAPI(title="RIKSDO Studio Wan Backend", version="0.1.0")
_jobs = {}
_lock = threading.Lock()
_pipeline = None
_pipeline_lock = threading.Lock()
_worker = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=1200)
    negative_prompt: str = Field(default="low quality, blurry, distorted, flicker", max_length=1200)
    seed: Optional[int] = None


def check_auth(x_api_key: Optional[str]):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def load_pipeline():
    global _pipeline
    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline
        if not MODEL_DIR or not Path(MODEL_DIR).exists():
            raise RuntimeError(f"WAN_MODEL_DIR does not exist: {MODEL_DIR!r}")
        import torch
        from diffusers import WanPipeline
        kwargs = {"torch_dtype": torch.float16}
        # Load the base Diffusers pipeline. For a custom FP16 transformer folder,
        # load it explicitly and pass it to WanPipeline.from_pretrained.
        transformer = None
        if TRANSFORMER_DIR and Path(TRANSFORMER_DIR).exists():
            from diffusers import WanTransformer3DModel
            transformer = WanTransformer3DModel.from_pretrained(
                TRANSFORMER_DIR, torch_dtype=torch.float16
            )
        if transformer is not None:
            _pipeline = WanPipeline.from_pretrained(
                MODEL_DIR, transformer=transformer, **kwargs
            )
        else:
            _pipeline = WanPipeline.from_pretrained(MODEL_DIR, **kwargs)
        # Keep weights staged/offloaded rather than assuming they fit fully on a T4.
        if hasattr(_pipeline, "enable_model_cpu_offload"):
            _pipeline.enable_model_cpu_offload()
        return _pipeline


def run_generation(job_id: str, request: GenerateRequest):
    try:
        with _lock:
            _jobs[job_id]["status"] = "loading"
            _jobs[job_id]["message"] = "Loading Wan 2.1 pipeline"
        import torch
        from diffusers.utils import export_to_video

        pipe = load_pipeline()
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
        if request.seed is not None:
            generator.manual_seed(request.seed)
        with _lock:
            _jobs[job_id]["status"] = "running"
            _jobs[job_id]["message"] = "Generating video"
        result = pipe(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            height=HEIGHT,
            width=WIDTH,
            num_frames=FRAMES,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            generator=generator,
        )
        frames = result.frames[0]
        target = OUTPUT_DIR / f"{job_id}.mp4"
        export_to_video(frames, str(target), fps=16)
        with _lock:
            _jobs[job_id].update(status="completed", message="Video ready", video=f"/v1/videos/{job_id}")
    except Exception as exc:
        with _lock:
            _jobs[job_id].update(status="failed", message=str(exc), error=traceback.format_exc())


@app.get("/health")
def health():
    return {"service": "riksdo-studio-wan", "status": "ok", "model_configured": bool(MODEL_DIR), "model_path_exists": bool(MODEL_DIR and Path(MODEL_DIR).exists())}


@app.post("/v1/videos")
def create_video(body: GenerateRequest, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    global _worker
    with _lock:
        if _worker is not None and _worker.is_alive():
            raise HTTPException(status_code=429, detail="A generation job is already running")
        job_id = str(uuid.uuid4())
        _jobs[job_id] = {"id": job_id, "status": "queued", "message": "Waiting for GPU", "video": None}
        _worker = threading.Thread(target=run_generation, args=(job_id, body), daemon=True)
        _worker.start()
    return {"id": job_id, "status": "queued"}


@app.get("/v1/videos/{job_id}")
def get_video_job(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.get("/v1/videos/{job_id}/file")
def download_video(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    target = OUTPUT_DIR / f"{job_id}.mp4"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Video is not ready")
    return FileResponse(target, media_type="video/mp4", filename=f"riksdo-{job_id}.mp4")
