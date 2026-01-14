from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np

class Tracker:
    def __init__(self, cfg: dict):
        self.tracker = DeepSort(
            max_age=cfg.get("max_age", 30),
            n_init=cfg.get("n_init", 3),
            nn_budget=cfg.get("nn_budget", 100)
        )

    def update(self, boxes: np.ndarray, frame_shape):
        """
        boxes : (N,4) in xyxy format.
        frame_shape : (H,W)
        Returns list of dicts:
            {id, class, bbox, image}
        """
        if len(boxes) == 0:
            return []

        # DeepSort принимает [x1,y1,w,h]
        dets = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            w, h = x2 - x1, y2 - y1
            dets.append([x1, y1, w, h])

        results = self.tracker.update_tracks(dets, frame_id=0,
                                            img=np.zeros(frame_shape))

        objects = []
        for track in results:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            x1, y1, x2, y2 = map(int, track.to_tlbr())
            # ROI – обрезаем из кадра (frame передаётся в CameraStream)
            roi = frame[y1:y2, x1:x2].copy()

            obj = {
                "id": track.track_id,
                "class": None,          # заполняем позже
                "bbox": [x1, y1, x2, y2],
                "image": roi
            }
            objects.append(obj)
        return objects
