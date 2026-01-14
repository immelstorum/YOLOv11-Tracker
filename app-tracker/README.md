# Vehicle Tracker Service

Сервис для детекции и трекинга легковых/грузовых автомобилей (10 классов) на RTSP‑потоках и видеофайлах.

## Быстрый старт

```bash
docker build -t vehicle-tracker:latest .
docker run -p 8000:8000 -v ./data:/app/data \
           -e "YAML_CONFIG=/app/config.yaml" \
           vehicle-tracker:latest