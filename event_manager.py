import json
import os
from datetime import datetime
import cv2

# Создаём папки
os.makedirs("events", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Глобальные переменные
events_db = []
event_counter = 0
log_file = "logs/events.log"


def create_event(detection, frame):
    """
    Создаёт событие из детекции
    Вызывается из detector.py
    """
    global event_counter, events_db

    event_counter += 1
    event_id = f"evt_{event_counter:06d}"

    # Сохраняем кадр события
    frame_path = f"events/{event_id}.jpg"
    cv2.imwrite(frame_path, frame)

    # Формируем событие по ТЗ (пункт 5.1)
    event = {
        "id": event_id,
        "timestamp": datetime.now().isoformat(),
        "event_type": "object_detected",
        "object_class": detection['class'],
        "confidence": detection['confidence'],
        "bbox": detection['bbox'],
        "frame_path": frame_path,
        "camera_id": "cam_01",
        "severity": "medium",
        "status": "new"
    }

    events_db.append(event)

    # Логируем событие
    log_event(f"Событие создано: {event_id} - {detection['class']} ({detection['confidence']:.2f})")
    print(f"[Событие] {event_id} - {detection['class']} ({detection['confidence']:.2f})")

    # Обновляем список событий в API
    try:
        from api import add_event
        add_event(event)
    except:
        pass

    return event


def get_all_events():
    """Возвращает все события"""
    return events_db


def get_events_count():
    """Возвращает количество событий"""
    return len(events_db)


def log_event(message):
    """Записывает событие в лог-файл"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def log_info(message):
    """Записывает информационное сообщение в лог"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] [INFO] {message}\n")
    print(f"[Лог] {message}")


def log_error(message):
    """Записывает ошибку в лог"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] [ERROR] {message}\n")
    print(f"[Ошибка] {message}")


# Для теста
if __name__ == "__main__":
    print("Тестирование Event Manager...")
    test_detection = {
        "class": "person",
        "confidence": 0.86,
        "bbox": {"x": 100, "y": 100, "width": 200, "height": 300}
    }
    # Создаём фейковый кадр
    frame = 255 * np.ones((480, 640, 3), dtype=np.uint8)
    event = create_event(test_detection, frame)
    print(f"Создано событие: {json.dumps(event, indent=2)}")
    print(f"Всего событий: {get_events_count()}")