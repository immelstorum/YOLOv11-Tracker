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
