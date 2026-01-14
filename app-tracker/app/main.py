from fastapi import FastAPI, BackgroundTasks, HTTPException
import asyncio
import yaml
import os
from pathlib import Path
from .camera_stream import CameraStreamManager
from .storage import ReportStorage
from fastapi.responses import FileResponse
from loguru import logger

# --------------------------------------------------------------------------- #
# Загрузка конфигурации
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

app = FastAPI(title="Vehicle Tracker Service")
manager = CameraStreamManager(cfg)
report_storage = ReportStorage(
    screenshots_dir=Path(cfg["storage"]["screenshots_dir"]),
    reports_dir=Path(cfg["storage"]["reports_dir"])
)

# --------------------------------------------------------------------------- #
@app.on_event("startup")
async def startup():
    logger.info("Starting camera streams…")
    await manager.start_all()

@app.on_event("shutdown")
async def shutdown():
    logger.info("Shutting down camera streams…")
    await manager.stop_all()


# --------------------------------------------------------------------------- #
@app.get("/health")
async def health_check() -> dict:
    return {"status": "ok"}


# --------------------------------------------------------------------------- #
@app.post("/process")
async def process_camera(camera_id: str, background_tasks: BackgroundTasks):
    """
    Запускает обработку указанной камеры.
    Если камера уже запущена – просто возвращаем OK.
    """
    if camera_id not in manager.cameras:
        raise HTTPException(status_code=404, detail="Camera not found")

    # В фоне будем сохранять отчёт по окончанию
    background_tasks.add_task(report_storage.generate_report, camera_id)

    return {"status": "processing", "camera_id": camera_id}


# --------------------------------------------------------------------------- #
@app.get("/report/{camera_id}")
async def get_report(camera_id: str):
    """
    Возвращает последний JSON‑отчёт для камеры.
    """
    report_path = report_storage.latest_report_path(camera_id)
    if not report_path:
        raise HTTPException(status_code=404, detail="Report not found")
    return {"report": open(report_path).read()}


# --------------------------------------------------------------------------- #
@app.get("/screenshots/{camera_id}/{filename}")
async def get_screenshot(camera_id: str, filename: str):
    path = Path(cfg["storage"]["screenshots_dir"]) / camera_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Screenshot not found")
    return FileResponse(path)

