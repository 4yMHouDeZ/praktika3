from event_manager import get_all_events

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import json
from datetime import datetime
import os

# ============================================
# 1. НАСТРОЙКА API
# ============================================

app = FastAPI(title="CV Module API", version="1.0")

# Глобальные переменные для хранения состояния (пока в памяти)
processing_status = {
    "status": "stopped",  # "running" | "stopped" | "error"
    "source": None,  # путь к видео или "camera"
    "fps": 0.0,
    "latency": 0.0,
    "frame_count": 0
}

events_list = []  # список событий
event_counter = 0

# Папка для хранения событий
os.makedirs("events", exist_ok=True)


# ============================================
# 2. МОДЕЛИ ДАННЫХ (структуры для API)
# ============================================

class BBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class Event(BaseModel):
    id: str
    timestamp: str
    event_type: str
    object_class: str
    confidence: float
    bbox: BBox
    frame_path: Optional[str] = None
    camera_id: str = "cam_01"
    severity: str = "medium"
    status: str = "new"


class StartRequest(BaseModel):
    source: str  # путь к видео или "0" для камеры


class ConfigRequest(BaseModel):
    confidence_threshold: float = 0.3
    source: Optional[str] = None


# ============================================
# 3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (для связи с другими модулями)
# ============================================

def add_event(detection_data: dict, frame=None):
    """
    Создаёт событие и добавляет его в список.
    Вызывается из модуля детекции при обнаружении объекта.
    """
    global event_counter

    event_counter += 1
    event_id = f"evt_{event_counter:06d}"

    # Сохраняем кадр если он передан
    frame_path = None
    if frame is not None:
        import cv2
        frame_path = f"events/{event_id}.jpg"
        cv2.imwrite(frame_path, frame)

    event = {
        "id": event_id,
        "timestamp": datetime.now().isoformat(),
        "event_type": detection_data.get("event_type", "object_detected"),
        "object_class": detection_data.get("class", "unknown"),
        "confidence": detection_data.get("confidence", 0.0),
        "bbox": detection_data.get("bbox", {"x": 0, "y": 0, "width": 0, "height": 0}),
        "frame_path": frame_path,
        "camera_id": "cam_01",
        "severity": detection_data.get("severity", "medium"),
        "status": "new"
    }

    events_list.append(event)
    print(f"[API] Новое событие: {event_id} - {event['object_class']}")
    return event


def update_status(status_data: dict):
    """Обновляет статус обработки (вызывается из модуля детекции)"""
    global processing_status
    processing_status.update(status_data)


# ============================================
# 4. ENDPOINTS (сами методы API)
# ============================================

@app.get("/health")
async def health():
    """Проверка работоспособности сервиса"""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/status")
async def get_status():
    """Текущий статус обработки"""
    return processing_status


@app.get("/events")
async def get_events(limit: int = 100):
    """Список последних событий (до limit штук)"""
    return events_list[-limit:]


@app.get("/events/{event_id}")
async def get_event(event_id: str):
    """Получение конкретного события по ID"""
    for event in events_list:
        if event["id"] == event_id:
            return event
    raise HTTPException(status_code=404, detail="Event not found")


@app.post("/start")
async def start_processing(request: StartRequest):
    """Запуск обработки видеопотока"""
    global processing_status

    if processing_status["status"] == "running":
        return {"status": "already_running", "message": "Обработка уже запущена"}

    processing_status["status"] = "running"
    processing_status["source"] = request.source

    # Здесь будет вызов вашего модуля детекции
    # Например: detector.start(request.source)

    return {
        "status": "started",
        "source": request.source,
        "message": "Обработка запущена"
    }


@app.post("/stop")
async def stop_processing():
    """Остановка обработки видеопотока"""
    global processing_status

    if processing_status["status"] == "stopped":
        return {"status": "already_stopped", "message": "Обработка уже остановлена"}

    processing_status["status"] = "stopped"

    # Здесь будет остановка вашего модуля детекции
    # Например: detector.stop()

    return {"status": "stopped", "message": "Обработка остановлена"}


@app.post("/config")
async def update_config(config: ConfigRequest):
    """Изменение конфигурации"""
    # Здесь можно обновлять порог уверенности и источник
    return {
        "status": "ok",
        "confidence_threshold": config.confidence_threshold,
        "source": config.source,
        "message": "Конфигурация обновлена"
    }


@app.get("/frame/latest")
async def get_latest_frame():
    """Возвращает последний обработанный кадр"""
    # В реальности вы будете возвращать изображение
    # Для MVP можно вернуть путь к последнему кадру
    return {
        "frame_path": "events/latest.jpg",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/metrics")
async def get_metrics():
    """Возвращает метрики производительности"""
    return {
        "fps": processing_status.get("fps", 0.0),
        "latency_ms": processing_status.get("latency", 0.0),
        "frame_count": processing_status.get("frame_count", 0),
        "events_count": len(events_list)
    }


# ============================================
# 5. ЗАПУСК СЕРВЕРА
# ============================================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

@app.get("/events")
async def get_events(limit: int = 100):
    """Список последних событий"""
    events = get_all_events()  # ← берём события из event_manager
    return events[-limit:]