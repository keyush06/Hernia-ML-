import asyncio
import os
import uuid
import yaml
from pathlib import Path
from datetime import datetime

from typing import List
from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from orchestrator import run_pipeline, BASE_DIR

app = FastAPI(title="Surgical NLP Pipeline")

UPLOAD_DIR = Path(BASE_DIR) / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# In-memory job tracking
jobs: dict[str, dict] = {}
log_queues: dict[str, asyncio.Queue] = {}


# ── Helpers ──────────────────────────────────────────────────

def get_specialties() -> list[str]:
    config_path = Path(BASE_DIR) / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return sorted(config.get("specialty", {}).keys())


def find_output_files(specialty: str) -> list[dict]:
    """Find eval artifact files for a completed job."""
    spec_dir = Path(BASE_DIR) / f"{specialty.upper()}_agent"
    files = []
    if not spec_dir.exists():
        return files
    for artifact in spec_dir.rglob("eval_artifacts/*"):
        if artifact.is_file():
            files.append({
                "name": artifact.name,
                "path": str(artifact),
                "size_kb": round(artifact.stat().st_size / 1024, 1),
                "branch": "MRMA" if "MRMA" in str(artifact) else "ARMA",
            })
    return files


# ── API Routes ───────────────────────────────────────────────

@app.get("/api/specialties")
async def api_specialties():
    return {"specialties": get_specialties()}


@app.post("/api/upload")
async def api_upload(
    specialty: str = Form(...),
    gtts_excel: UploadFile = File(...),
    arma_mapping: UploadFile = File(...),
    mrma_files: List[UploadFile] = File(None),
):
    spec_dir = UPLOAD_DIR / specialty
    spec_dir.mkdir(parents=True, exist_ok=True)

    # Save GTTS Excel
    gtts_path = spec_dir / "gtts_excel.xlsx"
    with open(gtts_path, "wb") as f:
        f.write(await gtts_excel.read())

    # Save ARMA mapping
    arma_path = spec_dir / "arma_mapping.xlsx"
    with open(arma_path, "wb") as f:
        f.write(await arma_mapping.read())

    # Save MRMA .txt files (from folder upload)
    mrma_count = 0
    if mrma_files:
        mrma_dir = spec_dir / "mrma_texts"
        mrma_dir.mkdir(exist_ok=True)
        for upload in mrma_files:
            if upload.filename and upload.filename.endswith(".txt"):
                # Strip any folder prefix from the filename
                fname = os.path.basename(upload.filename)
                with open(mrma_dir / fname, "wb") as f:
                    f.write(await upload.read())
                mrma_count += 1

    return {
        "status": "uploaded",
        "specialty": specialty,
        "gtts_excel": str(gtts_path),
        "arma_mapping": str(arma_path),
        "mrma_text_files": mrma_count,
    }


@app.post("/api/run")
async def api_run(
    specialty: str = Form(...),
    dataset: str = Form("both"),
):
    spec_dir = UPLOAD_DIR / specialty

    gtts_path = str(spec_dir / "gtts_excel.xlsx")
    arma_path = str(spec_dir / "arma_mapping.xlsx")
    mrma_dir = str(spec_dir / "mrma_texts")

    # Validate files exist
    if not os.path.exists(gtts_path):
        return JSONResponse(status_code=400, content={"error": "GTTS Excel not uploaded yet"})
    if not os.path.exists(arma_path):
        return JSONResponse(status_code=400, content={"error": "ARMA mapping not uploaded yet"})
    if dataset in ("mrma", "both") and not os.path.exists(mrma_dir):
        return JSONResponse(status_code=400, content={"error": "MRMA text files not uploaded yet"})

    job_id = str(uuid.uuid4())[:8]
    queue = asyncio.Queue()
    log_queues[job_id] = queue

    jobs[job_id] = {
        "specialty": specialty,
        "dataset": dataset,
        "status": "running",
        "started": datetime.now().isoformat(),
        "finished": None,
        "output_files": [],
    }

    def log_callback(msg):
        queue.put_nowait(str(msg))

    async def run_job():
        try:
            await run_pipeline(
                specialty=specialty,
                mrma_dir=mrma_dir,
                gtts_excel=gtts_path,
                arma_mapping_file=arma_path,
                dataset=dataset,
                log_callback=log_callback,
            )
            jobs[job_id]["status"] = "completed"
            jobs[job_id]["output_files"] = find_output_files(specialty)
            queue.put_nowait("__DONE__")
        except Exception as e:
            jobs[job_id]["status"] = "failed"
            queue.put_nowait(f"FATAL ERROR: {e}")
            queue.put_nowait("__DONE__")
        finally:
            jobs[job_id]["finished"] = datetime.now().isoformat()

    asyncio.create_task(run_job())

    return {"job_id": job_id, "status": "running"}


@app.websocket("/ws/logs/{job_id}")
async def ws_logs(websocket: WebSocket, job_id: str):
    await websocket.accept()
    queue = log_queues.get(job_id)
    if not queue:
        await websocket.send_text("ERROR: Unknown job_id")
        await websocket.close()
        return
    try:
        while True:
            msg = await queue.get()
            if msg == "__DONE__":
                await websocket.send_text(msg)
                break
            await websocket.send_text(msg)
    except WebSocketDisconnect:
        pass


@app.get("/api/jobs/{job_id}")
async def api_job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
    return job


@app.get("/api/download")
async def api_download(path: str):
    if not os.path.exists(path) or not path.startswith(BASE_DIR):
        return JSONResponse(status_code=404, content={"error": "File not found"})
    return FileResponse(path, filename=os.path.basename(path))


# ── Serve frontend ───────────────────────────────────────────
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
