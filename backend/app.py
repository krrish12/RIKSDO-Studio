import gc
import importlib
import os
import sys
import threading
import traceback
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

HERE = Path(__file__).resolve().parent
WAN_SOURCE_DIR = Path(os.getenv("WAN_SOURCE_DIR", str(HERE / "wan2.1"))).resolve()
MODEL_DIR = Path(os.getenv("WAN_MODEL_DIR", "")).resolve() if os.getenv("WAN_MODEL_DIR") else None
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./outputs")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv("API_KEY", "")
HEIGHT = int(os.getenv("WAN_HEIGHT", "480"))
WIDTH = int(os.getenv("WAN_WIDTH", "832"))
FRAMES = int(os.getenv("WAN_FRAMES", "41"))
STEPS = int(os.getenv("WAN_STEPS", "30"))
GUIDANCE = float(os.getenv("WAN_GUIDANCE", "6.0"))
SHIFT = float(os.getenv("WAN_SHIFT", "8.0"))
DEVICE_ID = int(os.getenv("WAN_DEVICE_ID", "0"))
JOB_TIMEOUT_NOTE = "Wan inference runs in-process; use the hosting platform's request/job limits."

app = FastAPI(title="RIKSDO Studio - Native Wan 2.1 Backend", version="0.3.0")
_jobs = {}
_lock = threading.Lock()
_worker = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=1200)
    negative_prompt: str = Field(default="", max_length=1200)
    seed: Optional[int] = None


def check_auth(x_api_key: Optional[str]):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def validate_runtime():
    required_source = [
        WAN_SOURCE_DIR / "wan" / "__init__.py",
        WAN_SOURCE_DIR / "wan" / "text2video.py",
        WAN_SOURCE_DIR / "wan" / "configs" / "__init__.py",
    ]
    missing_source = [str(p) for p in required_source if not p.is_file()]
    if missing_source:
        raise RuntimeError(
            "Official Wan 2.1 source submodule is missing or not initialized: "
            + ", ".join(missing_source)
            + ". Clone RIKSDO-Studio with --recurse-submodules."
        )
    if MODEL_DIR is None or not MODEL_DIR.is_dir():
        raise RuntimeError("WAN_MODEL_DIR must point to the complete native Wan2.1-T2V-1.3B checkpoint directory.")
    required_weights = [
        MODEL_DIR / "Wan2.1_VAE.pth",
        MODEL_DIR / "models_t5_umt5-xxl-enc-bf16.pth",
    ]
    missing_weights = [str(p) for p in required_weights if not p.is_file()]
    if missing_weights:
        raise RuntimeError("Required Wan weights are missing: " + ", ".join(missing_weights))
    if not any(MODEL_DIR.glob("*.safetensors")):
        raise RuntimeError(
            "No top-level Wan transformer .safetensors checkpoint was found. "
            "A Diffusers folder with only config files or LFS pointer files is not a complete native checkpoint."
        )


def run_generation(job_id: str, request: GenerateRequest):
    pipeline = None
    video = None
    try:
        with _lock:
            _jobs[job_id].update(status="loading", message="Validating official Wan source and native checkpoints")
        validate_runtime()

        # Import the original Wan package directly from the pinned source submodule.
        source_path = str(WAN_SOURCE_DIR)
        if source_path not in sys.path:
            sys.path.insert(0, source_path)
        importlib.invalidate_caches()
        import wan
        from wan.configs import SIZE_CONFIGS, WAN_CONFIGS
        from wan.utils.utils import cache_video

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Wan 2.1 inference.")
        if f"{WIDTH}*{HEIGHT}" not in SIZE_CONFIGS:
            raise RuntimeError(f"Unsupported Wan output size: {WIDTH}*{HEIGHT}")

        config = WAN_CONFIGS["t2v-1.3B"]
        with _lock:
            _jobs[job_id].update(status="loading", message="Loading original WanT2V model, T5 encoder and VAE")

        pipeline = wan.WanT2V(
            config=config,
            checkpoint_dir=str(MODEL_DIR),
            device_id=DEVICE_ID,
            rank=0,
            t5_fsdp=False,
            dit_fsdp=False,
            use_usp=False,
            t5_cpu=True,
        )

        with _lock:
            _jobs[job_id].update(status="running", message="Generating video with original Wan 2.1 T2V 1.3B")
        seed = -1 if request.seed is None else request.seed
        video = pipeline.generate(
            request.prompt,
            size=SIZE_CONFIGS[f"{WIDTH}*{HEIGHT}"],
            frame_num=FRAMES,
            shift=SHIFT,
            sample_solver="unipc",
            sampling_steps=STEPS,
            guide_scale=GUIDANCE,
            n_prompt=request.negative_prompt,
            seed=seed,
            offload_model=True,
        )

        target = OUTPUT_DIR / f"{job_id}.mp4"
        cache_video(
            tensor=video[None],
            save_file=str(target),
            fps=config.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        if not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError("Wan finished without producing a valid MP4 file.")

        with _lock:
            _jobs[job_id].update(
                status="completed",
                message="Video ready",
                video=f"/v1/videos/{job_id}/file",
                file_size=target.stat().st_size,
            )
    except Exception as exc:
        with _lock:
            _jobs[job_id].update(
                status="failed",
                message=str(exc),
                error=traceback.format_exc()[-8000:],
            )
    finally:
        video = None
        pipeline = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


@app.get("/health")
def health():
    source_ok = (WAN_SOURCE_DIR / "wan" / "text2video.py").is_file()
    model_ok = bool(MODEL_DIR and MODEL_DIR.is_dir())
    return {
        "service": "riksdo-studio-native-wan",
        "status": "ok",
        "engine": "WanT2V from official Wan2.1 source",
        "task": "t2v-1.3B",
        "source_configured": source_ok,
        "model_configured": model_ok,
        "ready": source_ok and model_ok,
    }


@app.post("/v1/videos")
def create_video(body: GenerateRequest, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    global _worker
    with _lock:
        if _worker is not None and _worker.is_alive():
            raise HTTPException(status_code=429, detail="A generation job is already running")
        job_id = str(uuid.uuid4())
        _jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "message": "Waiting for Wan GPU",
            "video": None,
        }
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
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Video is not ready")
    return FileResponse(target, media_type="video/mp4", filename=f"riksdo-{job_id}.mp4")
