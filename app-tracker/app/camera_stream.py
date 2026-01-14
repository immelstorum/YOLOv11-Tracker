import asyncio
from pathlib import Path
from typing import Dict
import cv2
import numpy as np
from .detector import YOLODetector
from .tracker import Tracker
from .storage import ReportStorage
from loguru import logger

class CameraStream:
    def __init__(self, cam_cfg: dict, detector, tracker, storage):
        self.id = cam_cfg["id"]
        self.url = cam_cfg["url"]
        self.detector = detector
        self.tracker = tracker
        self.storage = storage
        self.running = False
        self.cap = None
        self.task = None

    async def start(self):
        logger.info(f"[{self.id}] Starting stream")
        self.running = True
        self.cap = cv2.VideoCapture(self.url)
        if not self.cap.isOpened():
            logger.error(f"[{self.id}] Cannot open {self.url}")
            return
        self.task = asyncio.create_task(self._run())

    async def stop(self):
        logger.info(f"[{self.id}] Stopping stream")
        self.running = False
        if self.task:
            await self.task
        if self.cap:
            self.cap.release()

    async def _run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                logger.warning(f"[{self.id}] Frame read failed – reconnecting")
                await asyncio.sleep(5)
                continue

            # Детекция
            boxes, scores, classes = self.detector.infer(frame)

            # Трекинг (передаём frame для ROI‑обрезки)
            objects = self.tracker.update(boxes, frame.shape[:2])
            for obj in objects:
                img_obj   = obj["image"]
                class_id  = classes[obj["id"]]          # индекс класса по порядку
                obj_id    = obj["id"]
                bbox      = obj["bbox"]

                screenshot_path = self.storage.save_screenshot(
                    camera_id=self.id,
                    frame_number=int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)),
                    object_id=obj_id,
                    image=img_obj
                )
                # Добавляем запись в промежуточный отчёт
                self.storage.add_object_record(
                    camera_id=self.id,
                    class_id=class_id,
                    bbox=bbox,
                    frame=int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)),
                    screenshot=screenshot_path
                )

            await asyncio.sleep(0)

# --------------------------------------------------------------------------- #
class CameraStreamManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.detector = YOLODetector(cfg["model"])
        self.tracker  = Tracker(cfg["tracker"])
        self.storage  = ReportStorage(
            screenshots_dir=Path(cfg["storage"]["screenshots_dir"]),
            reports_dir=Path(cfg["storage"]["reports_dir"])
        )
        self.cameras: Dict[str, CameraStream] = {}

    async def start_all(self):
        for cam_cfg in self.cfg.get("cameras", []):
            stream = CameraStream(cam_cfg, self.detector, self.tracker, self.storage)
            await stream.start()
            self.cameras[cam_cfg["id"]] = stream

    async def stop_all(self):
        tasks = [stream.stop() for stream in self.cameras.values()]
        await asyncio.gather(*tasks)

