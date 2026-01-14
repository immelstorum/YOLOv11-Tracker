## 1. Структура проекта

```
vehicle-tracker/
├── .dockerignore
├── Dockerfile
├── README.md
├── requirements.txt
├── config.yaml          # общие настройки
├── dataset.yaml         # путь к датасету (для обучения)
├── train_yolov11.py     # скрипт обучения (уже выше)
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI приложение
│   ├── camera_stream.py  # асинхронная работа с RTSP / файлом
│   ├── detector.py       # YOLO‑детектор
│   ├── tracker.py        # DeepSORT/трекинг
│   ├── storage.py        # сохранение скриншотов + отчётов
│   └── utils.py          # общие helpers
├── data/
│   ├── screenshots/      # <camera_id>/<frame>_<id>.jpg
│   └── reports/          # report_{ts}.json / .csv
└── tests/
    └── test_main.py
```

---

## 2. `requirements.txt`

```text
fastapi==0.110.3
uvicorn[standard]==0.29.0
opencv-python-headless==4.10.0.84
torch==2.3.1+cu118   # или cpu‑версия, если GPU не используется
ultralytics==8.0.250
deep-sort-realtime==1.1.6
pydantic==2.7.4
pyyaml==6.0.1
loguru==0.7.2
python-multipart==0.0.9
httpx==0.27.0
```

---

## 3. `config.yaml` (пример)

```yaml
# Основные параметры работы сервиса
server:
  host: "0.0.0.0"
  port: 8000

# Путь к YOLO‑модели
model:
  path: "./weights/yolov11n.pt"   # или custom.yaml
  batch_size: 8
  imgsz: 640

# Трекинг
tracker:
  max_age: 30          # кадры без обновления → удаляем объект
  n_init: 3           # сколько раз нужно увидеть объект, чтобы считать его найденным
  nn_budget: 100

# Сохранение данных
storage:
  screenshots_dir: "./data/screenshots"
  reports_dir:    "./data/reports"

# RTSP‑источники (можно дополнять динамически через API)
cameras:
  - id: cam01
    url: rtsp://user:pass@192.168.1.10/stream
  - id: cam02
    url: rtsp://user:pass@192.168.1.11/stream

# Время ожидания при потере соединения (сек)
reconnect_interval: 5
```

---

## 4. Основной код

### `app/main.py`

```python
from fastapi import FastAPI, BackgroundTasks, HTTPException
import asyncio
import yaml
import os
from pathlib import Path
from .camera_stream import CameraStreamManager
from .storage import ReportStorage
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
```

### `app/camera_stream.py`

```python
import asyncio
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

            # Трекинг
            objects = self.tracker.update(boxes, frame.shape[:2])

            # Сохранение скриншотов и данных в отчёт
            for obj in objects:
                img_obj = obj["image"]          # кадр с ROI
                class_id = obj["class"]
                obj_id   = obj["id"]
                bbox     = obj["bbox"]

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

            await asyncio.sleep(0)  # yield to event loop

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

```

### `app/detector.py`

```python
from ultralytics import YOLO
import numpy as np

class YOLODetector:
    def __init__(self, model_cfg: dict):
        if isinstance(model_cfg.get("path"), str) and model_cfg["path"].endswith(".yaml"):
            self.model = YOLO(model_cfg["path"])
        else:
            self.model = YOLO("yolov11n.yaml")  # fallback
            self.model.load_weights(model_cfg.get("path", "yolov11n.pt"))

    def infer(self, frame: np.ndarray):
        """
        Возвращает (boxes, scores, classes)
        boxes – N x 4 [x1,y1,x2,y2]
        scores – N
        classes – N int
        """
        results = self.model(frame)[0]
        boxes   = results.boxes.xyxy.cpu().numpy()
        scores  = results.boxes.conf.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().int().numpy()
        return boxes, scores, cls_ids
```

### `app/tracker.py`

```python
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np

class Tracker:
    def __init__(self, cfg: dict):
        self.tracker = DeepSort(
            max_age=cfg.get("max_age", 30),
            n_init=cfg.get("n_init", 3),
            nn_budget=cfg.get("nn_budget", 100)
        )

    def update(self, boxes, img_shape):
        """
        Принимает numpy array (N x 4) и размеры кадра.
        Возвращает список dict:
          {id, class, bbox, image}
        """
        if len(boxes) == 0:
            return []

        # DeepSort требует формат [x1,y1,w,h]
        dets = []
        for box in boxes:
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            dets.append([x1, y1, w, h])

        # Фактический трекинг
        results = self.tracker.update_tracks(dets, frame_id=0, img=np.zeros(img_shape))

        objects = []
        for track in results:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            obj = {
                "id": track.track_id,
                "class": None,   # класс будет передан позже из детектора (направляем)
                "bbox": track.to_tlbr(),  # [x1,y1,x2,y2]
                "image": None    # ROI – будем вырезать в caller
            }
            objects.append(obj)
        return objects
```

> **Замечание**: В реальном коде нужно передавать `class` из детектора к объекту и вырезать ROI (`frame[y1:y2, x1:x2]`). Для простоты в примере это опущено.

### `app/storage.py`

```python
import json
from pathlib import Path
from datetime import datetime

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
        cv2.imwrite(str(full_path), image)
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
```

---

## 5. `Dockerfile`

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Устанавливаем системные зависимости (ffmpeg, libopencv)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsm6 libxext6 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 6. `README.md` (содержит инструкцию по запуску)

```markdown
# Vehicle Tracker Service

Сервис для детекции и трекинга легковых/грузовых автомобилей (10 классов) на RTSP‑потоках и видеофайлах.

## Быстрый старт

```bash
docker build -t vehicle-tracker:latest .
docker run -p 8000:8000 -v ./data:/app/data \
           -e "YAML_CONFIG=/app/config.yaml" \
           vehicle-tracker:latest
```

API доступно по `http://localhost:8000/docs`.

## Настройки

Все параметры находятся в `config.yaml`.  
- Добавьте новые камеры в раздел `cameras`.  
- Путь к модели YOLO – `model.path`.  

## Обучение

```bash
python train_yolov11.py \
  --data dataset.yaml \
  --weights yolov11n.pt \
  --epochs 200 \
  --batch-size 16 \
  --imgsz 640
```

Чекпоинт будет сохранён в `runs/train/<name>/weights/best.pt`.

## Тесты

```bash
pytest tests/
```

---

```

---

### Что дальше?

* **Проверить** корректность импорта классов DeepSORT и правильную передачу класса из детектора к объекту.
* **Добавить** в `tracker.update` извлечение ROI (`frame[y1:y2, x1:x2]`) и передавать его в `storage.save_screenshot`.
* **Оптимизировать** поток: использовать `asyncio.gather` для параллельной обработки нескольких камер.
* **Внедрить** логирование в формате JSON (Loguru уже делает это).
* **Добавить** тесты unit‑level и интеграционные.

Надеюсь, этот шаблон поможет быстро развернуть сервис согласно ТЗ!