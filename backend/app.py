import os
import uuid
import threading
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

WAN_SOURCE_DIR = Path(os.getenv("WAN_SOURCE_DIR", str(Path(__file__).resolve().parent / "wan2.1"))).resolve()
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
FPS = int(os.getenv("WAN_FPS", "16"))

app = FastAPI(title="RIKSDO Studio - Native Wan 2.1 Backend", version="0.2.0")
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
    generate_py = WAN_SOURCE_DIR / "generate.py"
    if not generate_py.is_file():
        raise RuntimeError(
            f"Original Wan 2.1 source not found. Set WAN_SOURCE_DIR to the extracted Wan2.1 source directory; expected {generate_py}"
        )
    if MODEL_DIR is None or not MODEL_DIR.is_dir():
        raise RuntimeError("WAN_MODEL_DIR must point to the original Wan2.1-T2V-1.3B checkpoint directory.")
    required = [
        MODEL_DIR / "Wan2.1_VAE.pth",
        MODEL_DIR / "models_t5_umt5-xxl-enc-bf16.pth",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise RuntimeError("Wan checkpoint files are missing: " + ", ".join(missing))
    if not any(MODEL_DIR.glob("*.safetensors")) and not any(MODEL_DIR.glob("*.pth")):
        raise RuntimeError("Wan transformer checkpoint files were not found in WAN_MODEL_DIR.")
    return generate_py


def run_generation(job_id: str, request: GenerateRequest):
    try:
        with _lock:
            _jobs[job_id].update(status="loading", message="Checking original Wan 2.1 source and checkpoints")
        generate_py = validate_runtime()
        target = OUTPUT_DIR / f"{job_id}.mp4"
        size = f"{WIDTH}*{HEIGHT}"
        command = [
            sys.executable, str(generate_py),
            "--task", "t2v-1.3B",
            "--size", size,
            "--ckpt_dir", str(MODEL_DIR),
            "--prompt", request.prompt,
            "--save_file", str(target),
            "--frame_num", str(FRAMES),
            "--sample_steps", str(STEPS),
            "--sample_shift", str(SHIFT),
            "--sample_guide_scale", str(GUIDANCE),
            "--sample_solver", "unipc",
            "--offload_model", "True",
            "--t5_cpu",
        ]
        if request.seed is not None:
            command.extend(["--base_seed", str(request.seed)])
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        with _lock:
            _jobs[job_id].update(status="running", message="Generating with original Wan 2.1 T2V 1.3B")
        completed = subprocess.run(
            command, cwd=str(WAN_SOURCE_DIR), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=int(os.getenv("WAN_JOB_TIMEOUT_SECONDS", "14400")),
        )
        if completed.returncode != 0:
            tail = (completed.stdout or "")[-6000:]
            raise RuntimeError(f"Native Wan generation failed (exit {completed.returncode}).\n{tail}")
        if not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError("Wan finished without producing a valid MP4 file.")
        with _lock:
            _jobs[job_id].update(
                status="completed", message="Video ready",
                video=f"/v1/videos/{job_id}/file",
                file_size=target.stat().st_size,
            )
    except Exception as exc:
        with _lock:
            _jobs[job_id].update(status="failed", message=str(exc), error=traceback.format_exc()[-8000:])


@app.get("/health")
def health():
    source_ok = (WAN_SOURCE_DIR / "generate.py").is_file()
    model_ok = bool(MODEL_DIR and MODEL_DIR.is_dir())
    return {
        "service": "riksdo-studio-native-wan",
        "status": "ok",
        "engine": "original Wan 2.1",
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
        _jobs[job_id] = {"id": job_id, "status": "queued", "message": "Waiting for Wan GPU", "video": None}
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
