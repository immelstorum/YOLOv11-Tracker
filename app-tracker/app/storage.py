import json
from pathlib import Path
from datetime import datetime
import cv2

class ReportStorage:
    def __init__(self, screenshots_dir: Path, reports_dir: Path):
        self.screenshots_dir = screenshots_dir
        self.reports_dir     = reports_dir
        self._records = {}  # {camera_id: [obj_records]}

    def save_screenshot(self, camera_id, frame_number, object_id, image):
        path = self.screenshots_dir / camera_id
        path.mkdir(parents=True, exist_ok=True)
        filename = f"{frame_number}_{object_id}.jpg"
        full_path = path / filename
        cv2.imwrite(str(full_path), image)   # ← сохраняем ROI
        return str(full_path)

    def add_object_record(self, camera_id, class_id, bbox, frame, screenshot):
        rec = {
            "class": int(class_id),
            "bbox": [int(v) for v in bbox],
            "frame": frame,
            "screenshot": screenshot
        }
        self._records.setdefault(camera_id, []).append(rec)

    def generate_report(self, camera_id: str):
        """
        Сохраняет JSON‑отчёт и очищает буфер.
        """
        records = self._records.get(camera_id, [])
        if not records:
            return

        report = {
            "camera_id": camera_id,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "objects": records
        }
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.json"
        path = self.reports_dir / camera_id
        path.mkdir(parents=True, exist_ok=True)
        json_path = path / filename
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)

        # Очистить буфер
        self._records[camera_id] = []

    def latest_report_path(self, camera_id: str):
        path = self.reports_dir / camera_id
        if not path.exists():
            return None
        files = sorted(path.glob("report_*.json"))
        return str(files[-1]) if files else None
