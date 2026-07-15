import threading
import uvicorn
import sys
import os

# Импортируем ваше API
from api import app

# Импортируем детектор
from detector import Detector

print("=" * 60)
print("🚀 CV-МОДУЛЬ ДЛЯ LICHEE PI 4A (МИНИМАЛЬНАЯ ВЕРСИЯ)")
print("=" * 60)

# 1. Создаём экземпляр детектора
detector = Detector()
detector.load_model()


# 2. Запускаем детектор в отдельном потоке
def run_detector():
    """Запускает детектор с камеры или видео"""
    # Замените 0 на 'video1.mov' для запуска с файла
    detector.start(0)


thread = threading.Thread(target=run_detector, daemon=True)
thread.start()

print("[Главный] Детектор запущен в фоновом режиме")

# 3. Запускаем API
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("✅ СИСТЕМА ЗАПУЩЕНА!")
    print("📡 API: http://127.0.0.1:8000")
    print("📖 Документация: http://127.0.0.1:8000/docs")
    print("📋 События: http://127.0.0.1:8000/events")
    print("=" * 60 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=8000)