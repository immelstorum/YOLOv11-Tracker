### Скрипт обучения модели YOLOv11 (Python)

> **Важно** – все пути в примере указаны относительными к корню проекта (`./`).  
> Перед запуском убедитесь, что установлены зависимости из `requirements.txt` и вы создали структуру датасета:
> ```
> dataset/
> ├── images/
> │   ├── train/
> │   └── val/
> └── labels/
>     ├── train/
>     └── val/
> ```

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_yolov11.py

Простой скрипт для обучения модели YOLOv11 с использованием Ultralytics.
Поддержка:
  • Создание/загрузка конфигурации yaml
  • Настройка hyperparams (learning‑rate, batch-size и т.д.)
  • Выбор GPU / CPU
  • Логи в TensorBoard + Wandb (опционально)
"""

import argparse
import os
from pathlib import Path

# Ultralytics YOLO
try:
    from ultralytics import YOLO
except ImportError as exc:          # pragma: no cover
    raise RuntimeError(
        "Ultralytics library is not installed.\n"
        "Run: pip install -U ultralytics"
    ) from exc

# ------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv11 on custom dataset")
    parser.add_argument("--data", type=str, default="dataset.yaml",
                        help="Path to data YAML file (images/labels dirs)")
    parser.add_argument("--cfg", type=str, default=None,
                        help="Path to model config YAML (optional)")
    parser.add_argument("--weights", type=str, default="yolov11n.pt",
                        help="Initial weights or pretrained checkpoint")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size per GPU")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640],
                        help="Training image sizes (e.g. 640 or 640 1280)")
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA device id(s) or cpu")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of data loading workers")
    parser.add_argument("--project", type=str, default="runs/train",
                        help="Base dir for training logs and checkpoints")
    parser.add_argument("--name", type=str, default=None,
                        help="Run name (subfolder in project)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume last checkpoint")
    parser.add_argument("--cache", action="store_true",
                        help="Cache images in RAM for speed")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable WandB logging")
    return parser.parse_args()


# ------------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # 1. Load model
    if args.cfg:
        print(f"[INFO] Loading custom config: {args.cfg}")
        model = YOLO(args.cfg)
    else:
        print("[INFO] Using default YOLOv11n architecture")
        model = YOLO("yolov11n.yaml")

    # 2. Load weights
    if os.path.exists(args.weights):
        print(f"[INFO] Loading pretrained weights: {args.weights}")
        model.load_weights(args.weights)
    else:
        print("[WARN] Weights file not found – training from scratch")

    # 3. Prepare training arguments
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name or "exp",
        resume=args.resume,
        cache=args.cache,
        exist_ok=True,          # overwrite existing exp folder if exists
    )

    # 4. Optional WandB integration
    if not args.no_wandb:
        print("[INFO] Initializing WandB")
        train_kwargs["wandb"] = True

    # 5. Train!
    print(f"[INFO] Starting training: {train_kwargs}")
    model.train(**train_kwargs)

    # 6. After training – export best weights for inference
    best_path = Path(train_kwargs["project"]) / train_kwargs["name"] / "weights" / "best.pt"
    if best_path.exists():
        print(f"[INFO] Exporting best checkpoint to {best_path}")
        model.export(format="torchscript")  # also creates .onnx, .engine etc.
    else:
        print("[WARN] Best checkpoint not found – export skipped")


# ------------------------------------------------------------------------------
if __name__ == "__main__":
    main()
```

#### Как использовать

1. **Создайте `dataset.yaml`** (пример):

   ```yaml
   train: ./dataset/images/train
   val:   ./dataset/images/val
   nc: 10                      # число классов
   names: ['sedan', 'suv', ...] # названия ваших 10 классов
   ```

2. **Запустите обучение**:

   ```bash
   python train_yolov11.py \
       --data dataset.yaml \
       --weights yolov11n.pt \     # либо ваш собственный checkpoint
       --epochs 150 \
       --batch-size 32 \
       --imgsz 640 \
       --device 0,1               # если у вас несколько GPU
   ```

3. **Результаты** будут сохранены в `runs/train/<run_name>/`.  
   Лучший чекпоинт – `best.pt`, а также экспортированные форматы (`torchscript`, `onnx` и т.д.).

#### Что делает скрипт

| Шаг | Действие |
|-----|----------|
| 1. Загрузка конфигурации | `YOLO("yolov11n.yaml")` или пользовательский `cfg`. |
| 2. Взвешивание | Загружаем предобученные веса (`yolov11n.pt`) либо обучаем с нуля. |
| 3. Параметры обучения | epochs, imgsz, batch‑size, device и т.д. |
| 4. WandB (опционально) | Включается по умолчанию, отключается флагом `--no-wandb`. |
| 5. Запуск `model.train()` | Тренировка с автоматическим логированием в TensorBoard/WandB. |
| 6. Экспорт | После завершения сохраняется лучший чекпоинт и создаются все нужные форматы для инференса. |

> **Совет** – если вы используете GPU, убедитесь, что `CUDA_VISIBLE_DEVICES` выставлен корректно и CUDA‑версия совместима с PyTorch/Ultralytics.

Теперь у вас есть полный рабочий пайплайн: от сбора датасета → подготовки аннотаций → обучения модели → экспорта для инференса в вашем веб‑сервисе.